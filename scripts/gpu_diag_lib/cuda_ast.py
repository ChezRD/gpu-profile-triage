"""C++/CUDA AST & lexical-mask client backed by the official `tree-sitter` CLI + `tree-sitter-cuda` grammar.

Execution chain (strict `host -> docker` parity):
  1. Host `tree-sitter` binary (when `GPU_TRIAGE_TREE_SITTER_BIN` or `PATH` provides `tree-sitter`
     configured with a `tree-sitter-cuda` grammar, e.g. `GPU_TRIAGE_TREE_SITTER_CONFIG`).
  2. Warm `gpu-triage-faial:2024.08` Docker container (`/usr/local/bin/tree-sitter` +
     `/opt/tree-sitter/lib/cuda.so` + `/opt/tree-sitter/config.json`) via `docker_tool.py`.

Zero hand-rolled C++/CUDA parser in Python; only a small XML-to-AST walker and conservative
integer interval evaluator (`eval_int_bounds_tokens`) for `constexpr` SMEM array bounds.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .common import get_work_tmp_root, run_cmd
from .docker_tool import acquire_docker_session, docker_daemon_ready, run_in_docker_session

IntBounds = tuple[int, int]

_DOCKER_TS_BIN = "/usr/local/bin/tree-sitter"
_DOCKER_TS_CFG = "/opt/tree-sitter/config.json"

_SIZEOF_TYPES: dict[str, int] = {
    "bool": 1, "char": 1, "int8_t": 1, "uint8_t": 1,
    "short": 2, "int16_t": 2, "uint16_t": 2,
    "half": 2, "__half": 2, "__nv_bfloat16": 2, "nv_bfloat16": 2,
    "int": 4, "unsigned": 4, "unsigned int": 4, "int32_t": 4, "uint32_t": 4,
    "float": 4, "half2": 4, "__half2": 4, "__nv_bfloat162": 4,
    "long": 8, "int64_t": 8, "uint64_t": 8, "size_t": 8, "double": 8,
    "float2": 8, "int2": 8, "uint2": 8,
    "float4": 16, "int4": 16, "uint4": 16, "double2": 16,
}

_INT_BASE_TYPES = frozenset({
    "bool", "char", "short", "int", "long", "signed", "unsigned", "unsigned int",
    "size_t", "ptrdiff_t", "intptr_t", "uintptr_t",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "auto",
})

_HELPER_EXCLUDED = frozenset({
    "main", "if", "else", "for", "while", "do", "switch", "case", "return",
    "sizeof", "alignof", "decltype", "static_assert",
})

_PP_TOK_RE = re.compile(
    r"0[xXbB][0-9a-fA-F']+[uUlL]*|\d[0-9']*[uUlL]*|[A-Za-z_][A-Za-z0-9_]*|"
    r"<<=|>>=|->\*|\.\.\.|::|->|<<|>>|<=|>=|==|!=|&&|\|\||[+\-*/%&|^]=|\+\+|--|\S"
)
_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_ZERO_COND_SET = frozenset({"0", "0u", "0U", "0l", "0L", "false"})


@dataclass(frozen=True)
class Tok:
    kind: str  # ID, NUM, OP, STR
    text: str
    line: int


@dataclass
class DefineDecl:
    name: str
    expr_tokens: list[Tok]
    line: int


@dataclass
class TypeAliasDecl:
    name: str
    target_type: str
    is_const: bool
    ptr_depth: int
    line: int


@dataclass
class ConstDecl:
    name: str
    expr_tokens: list[Tok]
    line: int


@dataclass
class EnumItem:
    name: str
    expr_tokens: list[Tok] | None
    line: int


@dataclass
class EnumDecl:
    name: str | None
    items: list[EnumItem]
    line: int


@dataclass
class VarDecl:
    storage_quals: tuple[str, ...]
    is_pointee_const: bool
    base_type: str
    ptr_depth: int
    is_restrict: bool
    name: str
    array_dims: list[list[Tok]]
    init_tokens: list[Tok]
    line: int
    end_line: int
    is_param: bool = False


@dataclass
class CallExpr:
    callee: str
    args: list[list[Tok]]
    line: int


@dataclass
class CastExpr:
    cast_kind: str
    target_type: str
    target_ptr_depth: int
    target_is_const: bool
    arg_tokens: list[Tok]
    line: int


@dataclass
class AssignExpr:
    lhs_tokens: list[Tok]
    rhs_tokens: list[Tok]
    line: int


@dataclass
class ScopeBlock:
    kind: str  # tu, namespace, record, function, block
    name: str | None = None
    template_params: tuple[str, ...] = ()
    params: list[VarDecl] = field(default_factory=list)
    items: list[Any] = field(default_factory=list)
    line: int = 1


@dataclass
class ParsedCudaTU:
    tu: ScopeBlock
    masked_no_str: str
    masked_comments_only: str
    helpers: list[dict[str, Any]]
    globals: list[dict[str, Any]]
    asms: list[dict[str, Any]]
    launches: list[dict[str, Any]]


# Process-local SHA-256 AST cache (avoids duplicate `tree-sitter` invocations across audit/hygiene)
_AST_CACHE: dict[str, ParsedCudaTU] = {}
_HOST_TS_PROBE: tuple[str, list[str]] | None | bool = False  # False = unprobed, None = unavailable


def resolve_tree_sitter_backend() -> tuple[str, str | None, list[str]]:
    """Resolve `host -> docker` backend for the official `tree-sitter` CLI + `tree-sitter-cuda` grammar."""
    global _HOST_TS_PROBE
    if _HOST_TS_PROBE is False:
        cand = os.environ.get("GPU_TRIAGE_TREE_SITTER_BIN", "").strip() or shutil.which("tree-sitter")
        if cand:
            cfg = os.environ.get("GPU_TRIAGE_TREE_SITTER_CONFIG", "").strip()
            extra: list[str] = ["--config-path", cfg] if cfg else []
            # Probe once that host tree-sitter actually has a CUDA grammar registered for `.cu`
            try:
                with tempfile.NamedTemporaryFile("w", suffix=".cu", delete=False, encoding="utf-8") as tf:
                    tf.write("__global__ void _ts_probe() {}\n")
                    tpath = tf.name
                try:
                    r = run_cmd([cand, "parse", *extra, "--xml", tpath], timeout=10)
                    if r.returncode == 0 and "<translation_unit" in (r.stdout or ""):
                        _HOST_TS_PROBE = (cand, extra)
                    else:
                        _HOST_TS_PROBE = None
                finally:
                    Path(tpath).unlink(missing_ok=True)
            except Exception:
                _HOST_TS_PROBE = None
        else:
            _HOST_TS_PROBE = None
    if isinstance(_HOST_TS_PROBE, tuple):
        return ("host", _HOST_TS_PROBE[0], _HOST_TS_PROBE[1])
    return ("docker", _DOCKER_TS_BIN, ["--config-path", _DOCKER_TS_CFG, "--scope", "source.cpp"])


def _normalize_cuda_attrs_same_len(src: str) -> bytes:
    """UTF-8 byte-length-preserving normalization of 3 CUDA attributes absent in tree-sitter-cuda v0.21.2.

    Skips comments (`//`, `/* */`), strings, char literals, and raw strings (`R"delim(...)delim"`) so
    parens inside comments/strings never erase code, and replaces each masked UTF-8 byte (except `\\n`)
    with `0x20` so `tree-sitter` byte columns (`scol`/`ecol`) remain 100% aligned with `src.encode('utf-8')`.
    """
    raw = src.encode("utf-8", errors="replace")
    if b"__align__" not in raw and b"__maxnreg__" not in raw and b"__cluster_dims__" not in raw:
        return raw
    buf = bytearray(raw)
    n = len(buf)
    i = 0
    while i < n:
        b = buf[i]
        # Line comment //
        if b == 47 and i + 1 < n and buf[i + 1] == 47:
            nl = buf.find(b"\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        # Block comment /* ... */
        if b == 47 and i + 1 < n and buf[i + 1] == 42:
            end_c = buf.find(b"*/", i + 2)
            i = n if end_c == -1 else end_c + 2
            continue
        # Raw string literal: optional u8/u/U/L + R"delim(...)delim"
        if (
            (b == 82 and i + 1 < n and buf[i + 1] == 34)
            or (b in (117, 85, 76) and i + 2 < n and buf[i + 1] == 82 and buf[i + 2] == 34)
            or (b == 117 and i + 3 < n and buf[i + 1] == 56 and buf[i + 2] == 82 and buf[i + 3] == 34)
        ):
            q = buf.find(b'"', i)
            d_end = q + 1
            while d_end < n and buf[d_end] not in (40, 10) and (d_end - (q + 1)) <= 16:
                d_end += 1
            if d_end < n and buf[d_end] == 40:
                close_seq = b")" + bytes(buf[q + 1 : d_end]) + b'"'
                end_r = buf.find(close_seq, d_end + 1)
                i = n if end_r == -1 else end_r + len(close_seq)
                continue
        # Numeric literal (C++14 digit separators like 1'000, 0xFF'FF, 1.5e-3)
        if 48 <= b <= 57:
            i += 1
            while i < n:
                c = buf[i]
                if (48 <= c <= 57) or (65 <= c <= 90) or (97 <= c <= 122) or c in (95, 46):
                    if c in (101, 69, 112, 80) and i + 1 < n and buf[i + 1] in (43, 45):
                        i += 2
                        continue
                    i += 1
                    continue
                if c == 39 and i + 1 < n and ((48 <= buf[i + 1] <= 57) or (65 <= buf[i + 1] <= 70) or (97 <= buf[i + 1] <= 102)):
                    i += 2
                    continue
                break
            continue
        # String / char literal
        if b in (34, 39):
            q_b = b
            i += 1
            while i < n:
                if buf[i] == 92 and i + 1 < n:
                    i += 2
                    continue
                if buf[i] == q_b:
                    i += 1
                    break
                if q_b == 39 and buf[i] == 10:
                    break
                i += 1
            continue
        # Identifier
        if (65 <= b <= 90) or (97 <= b <= 122) or b == 95:
            start = i
            i += 1
            while i < n and ((65 <= buf[i] <= 90) or (97 <= buf[i] <= 122) or (48 <= buf[i] <= 57) or buf[i] == 95):
                i += 1
            ident = bytes(buf[start:i])
            if ident == b"__align__":
                buf[start:i] = b"alignas  "
            elif ident in (b"__maxnreg__", b"__cluster_dims__"):
                j = i
                while j < n and buf[j] in (32, 9, 13, 10):
                    j += 1
                if j < n and buf[j] == 40:
                    depth = 1
                    j += 1
                    while j < n and depth > 0:
                        if buf[j] == 47 and j + 1 < n and buf[j + 1] == 47:
                            nl = buf.find(b"\n", j + 2)
                            j = n if nl == -1 else nl + 1
                            continue
                        if buf[j] == 47 and j + 1 < n and buf[j + 1] == 42:
                            ec = buf.find(b"*/", j + 2)
                            j = n if ec == -1 else ec + 2
                            continue
                        if buf[j] == 40:
                            depth += 1
                        elif buf[j] == 41:
                            depth -= 1
                        j += 1
                    if depth == 0:
                        for k in range(start, j):
                            if buf[k] != 10:
                                buf[k] = 32
                        i = j
            continue
        i += 1
    return bytes(buf)


def _trim_ts_xml_doc(chunk: str) -> str:
    """Strip any non-XML `tree-sitter` parse-error summary tail emitted after the root closing tag."""
    s = chunk.strip()
    m_open = re.match(r"^(?:<\?xml[^>]*\?>\s*)?<([A-Za-z_][A-Za-z0-9_:-]*)\b", s)
    if m_open:
        end_tag = f"</{m_open.group(1)}>"
        idx = s.rfind(end_tag)
        if idx != -1:
            return s[: idx + len(end_tag)]
    end_tag = "</translation_unit>"
    idx = s.rfind(end_tag)
    if idx != -1:
        return s[: idx + len(end_tag)]
    return s


def _run_tree_sitter_xml_batch(sources: list[str]) -> list[str]:
    """Parse one or more CUDA sources in a single `tree-sitter parse --xml` invocation (`host -> docker`)."""
    if not sources:
        return []
    backend, bin_path, extra_args = resolve_tree_sitter_backend()
    work_root = get_work_tmp_root()
    with tempfile.TemporaryDirectory(prefix="ts_ast_", dir=str(work_root)) as td:
        td_path = Path(td)
        paths: list[str] = []
        for idx, src in enumerate(sources):
            fp = td_path / f"f{idx}.cu"
            fp.write_bytes(_normalize_cuda_attrs_same_len(src))
            paths.append(str(fp))

        cli_args = ["parse", *extra_args, "--xml", *paths]
        if backend == "host" and bin_path:
            res = run_cmd([bin_path, *cli_args], timeout=60)
        else:
            ok, err = docker_daemon_ready()
            if not ok:
                raise RuntimeError(
                    f"CUDA AST parsing requires `tree-sitter` (with CUDA grammar) on host or Docker (`gpu-triage-faial:2024.08`), "
                    f"but Docker is unavailable: {err or 'daemon not reachable'}"
                )
            with acquire_docker_session("faial", required_paths=[work_root], ro_paths=[work_root]) as sess:
                res = run_in_docker_session(sess, _DOCKER_TS_BIN, cli_args, timeout=60)

        stdout = res.stdout or ""
        parts = [_trim_ts_xml_doc(p) for p in stdout.split('<?xml version="1.0"?>') if p.strip()]
        if len(parts) != len(sources):
            stderr_snip = (res.stderr or "").strip()[:300]
            raise RuntimeError(
                f"tree-sitter parse --xml returned {len(parts)} AST(s) for {len(sources)} source(s) "
                f"(rc={res.returncode}): {stderr_snip}"
            )
        return parts


# ---------------------------------------------------------------------------
# XML AST -> Structured `ParsedCudaTU` (zero hand-rolled C++ parsing!)
# ---------------------------------------------------------------------------

def _pos_tables(src: str) -> tuple[bytes, list[int], list[int]]:
    """Build O(1) `(row, byte_col) -> utf8_byte_offset` and `utf8_byte_offset -> str_char_offset` tables."""
    raw = src.encode("utf-8", errors="replace")
    line_starts: list[int] = [0]
    i = 0
    while True:
        nl = raw.find(b"\n", i)
        if nl == -1:
            break
        line_starts.append(nl + 1)
        i = nl + 1
    # Fast path for pure-ASCII files (99.9% of CUDA sources): byte offset == char offset
    if len(raw) == len(src):
        return raw, line_starts, []
    b2c = [0] * (len(raw) + 1)
    boff = 0
    for ci, ch in enumerate(src):
        blen = len(ch.encode("utf-8", errors="replace"))
        for k in range(blen):
            b2c[boff + k] = ci
        boff += blen
    b2c[len(raw)] = len(src)
    return raw, line_starts, b2c


def _node_byte_span(el: ET.Element, line_starts: list[int], raw_len: int) -> tuple[int, int]:
    sr = int(el.attrib.get("srow", "0"))
    sc = int(el.attrib.get("scol", "0"))
    er = int(el.attrib.get("erow", "0"))
    ec = int(el.attrib.get("ecol", "0"))
    sb = (line_starts[sr] + sc) if sr < len(line_starts) else raw_len
    eb = (line_starts[er] + ec) if er < len(line_starts) else raw_len
    return min(sb, raw_len), min(eb, raw_len)


def _node_lines(el: ET.Element) -> tuple[int, int]:
    sr = int(el.attrib.get("srow", "0"))
    er = int(el.attrib.get("erow", "0"))
    ec = int(el.attrib.get("ecol", "0"))
    start_ln = sr + 1
    end_ln = er if (ec == 0 and er > sr) else (er + 1)
    return start_ln, max(start_ln, end_ln)


def _child_by_field(el: ET.Element, name: str) -> ET.Element | None:
    for ch in el:
        if ch.attrib.get("field") == name:
            return ch
    return None


def _children_by_field(el: ET.Element, name: str) -> list[ET.Element]:
    return [ch for ch in el if ch.attrib.get("field") == name]


def _raw_slice(el: ET.Element, raw: bytes, line_starts: list[int]) -> str:
    sb, eb = _node_byte_span(el, line_starts, len(raw))
    return raw[sb:eb].decode("utf-8", errors="replace")


def _lex_anon_text(text: str | None, line: int, out: list[Tok]) -> None:
    if not text:
        return
    for tok in _PP_TOK_RE.findall(text):
        c0 = tok[0]
        if c0.isdigit():
            kind = "NUM"
        elif c0.isalpha() or c0 == "_":
            kind = "ID"
        else:
            kind = "OP"
        out.append(Tok(kind, tok, line))


def _node_tokens(el: ET.Element, raw: bytes, line_starts: list[int]) -> list[Tok]:
    """Extract ordered `Tok` list from a `tree-sitter` XML subtree."""
    out: list[Tok] = []

    def _walk(node: ET.Element) -> None:
        tag = node.tag
        if tag == "comment":
            return
        ln = int(node.attrib.get("srow", "0")) + 1
        if tag in ("string_literal", "raw_string_literal", "char_literal"):
            out.append(Tok("STR", _raw_slice(node, raw, line_starts), ln))
            return
        if len(node) == 0:
            txt = (node.text or "").strip()
            if not txt:
                return
            if tag == "number_literal" or txt[0].isdigit() or (txt[0] == "." and len(txt) > 1 and txt[1].isdigit()):
                out.append(Tok("NUM", txt, ln))
            elif txt[0].isalpha() or txt[0] == "_":
                out.append(Tok("ID", txt, ln))
            else:
                out.append(Tok("OP", txt, ln))
            return
        _lex_anon_text(node.text, ln, out)
        for ch in node:
            _walk(ch)
            ch_end_ln = int(ch.attrib.get("erow", str(ln - 1))) + 1
            _lex_anon_text(ch.tail, ch_end_ln, out)

    _walk(el)
    return out


def _extract_type_name(tnode: ET.Element | None, raw: bytes, line_starts: list[int]) -> str:
    if tnode is None:
        return ""
    tag = tnode.tag
    if tag == "sized_type_specifier":
        txt = _raw_slice(tnode, raw, line_starts)
        ws = set(re.findall(r"[A-Za-z_]+", txt))
        has_u = "unsigned" in ws
        if "double" in ws:
            return "double"
        if "char" in ws:
            return "uint8_t" if has_u else "char"
        if "short" in ws:
            return "uint16_t" if has_u else "short"
        if "long" in ws:
            return "uint64_t" if has_u else "long"
        return "unsigned int" if has_u else "int"
    if tag in ("struct_specifier", "class_specifier", "union_specifier", "enum_specifier"):
        nm = _child_by_field(tnode, "name")
        return _raw_slice(nm, raw, line_starts).strip() if nm is not None else ""
    if tag == "template_type":
        nm = _child_by_field(tnode, "name")
        return _extract_type_name(nm, raw, line_starts)
    return re.sub(r"\s+", "", _raw_slice(tnode, raw, line_starts))


def _unpack_type_descriptor(td: ET.Element | None, raw: bytes, line_starts: list[int]) -> tuple[str, bool, int]:
    if td is None:
        return ("", False, 0)
    base_type = _extract_type_name(_child_by_field(td, "type"), raw, line_starts)
    is_const = any(ch.tag == "type_qualifier" and _raw_slice(ch, raw, line_starts).strip() == "const" for ch in td)
    ptr_depth = 0
    d = _child_by_field(td, "declarator")
    while d is not None:
        if d.tag == "abstract_pointer_declarator":
            ptr_depth += 1
            d = _child_by_field(d, "declarator")
        elif d.tag == "abstract_reference_declarator":
            d = next(iter(d), None)
        else:
            break
    return (base_type, is_const, ptr_depth)


def _collect_decl_quals(el: ET.Element, raw: bytes, line_starts: list[int]) -> set[str]:
    quals: set[str] = set()
    # Direct anonymous text (e.g. `__global__`, `__device__`, `__forceinline__` directly on `function_definition`)
    for piece in [el.text, *(ch.tail for ch in el)]:
        if piece:
            for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", piece):
                quals.add(w)
    for ch in el:
        if ch.tag in ("type_qualifier", "storage_class_specifier"):
            w = _raw_slice(ch, raw, line_starts).strip()
            if w in ("const", "constexpr", "consteval", "__shared__", "extern", "static", "inline",
                     "__device__", "__host__", "__global__", "__forceinline__", "__constant__", "volatile"):
                quals.add(w)
    return quals


def _decl_child(el: ET.Element) -> ET.Element | None:
    sub = _child_by_field(el, "declarator")
    return sub if sub is not None else next(iter(el), None)


def _unwrap_declarator(
    d: ET.Element | None, raw: bytes, line_starts: list[int]
) -> tuple[ET.Element | None, int, bool, list[list[Tok]], ET.Element | None]:
    """Return `(name_el, ptr_depth, is_restrict, array_dims, init_el)`."""
    init_el: ET.Element | None = None
    if d is not None and d.tag == "init_declarator":
        init_el = _child_by_field(d, "value")
        d = _child_by_field(d, "declarator")
    ptr_depth = 0
    is_restrict = False
    rev_dims: list[list[Tok]] = []
    name_el: ET.Element | None = None
    while d is not None:
        tag = d.tag
        if tag == "pointer_declarator":
            ptr_depth += 1
            for ch in d:
                if ch.tag == "type_qualifier" and _raw_slice(ch, raw, line_starts).strip() in ("__restrict__", "__restrict", "restrict"):
                    is_restrict = True
            d = _child_by_field(d, "declarator")
        elif tag == "reference_declarator":
            d = next(iter(d), None)
        elif tag == "array_declarator":
            sz = _child_by_field(d, "size")
            rev_dims.append(_node_tokens(sz, raw, line_starts) if sz is not None else [])
            d = _child_by_field(d, "declarator")
        elif tag in ("parenthesized_declarator", "attributed_declarator"):
            d = _decl_child(d)
        elif tag in ("identifier", "field_identifier", "type_identifier"):
            name_el = d
            break
        else:
            break
    rev_dims.reverse()
    return (name_el, ptr_depth, is_restrict, rev_dims, init_el)


def _has_func_declarator(d: ET.Element | None) -> bool:
    while d is not None:
        if d.tag == "function_declarator":
            return True
        if d.tag in ("pointer_declarator", "reference_declarator", "parenthesized_declarator", "attributed_declarator"):
            d = _decl_child(d)
            continue
        return False
    return False


def _extract_func_name(d: ET.Element | None, raw: bytes, line_starts: list[int]) -> tuple[str | None, ET.Element | None, bool]:
    """Return `(name, name_el, is_method_or_operator)`."""
    while d is not None:
        tag = d.tag
        if tag in ("function_declarator", "pointer_declarator", "reference_declarator", "parenthesized_declarator", "attributed_declarator"):
            d = _decl_child(d)
            continue
        if tag == "template_function":
            d = _child_by_field(d, "name")
            continue
        if tag in ("qualified_identifier", "destructor_name", "operator_name"):
            nm_el = _child_by_field(d, "name") if tag == "qualified_identifier" else d
            nm_el = nm_el if nm_el is not None else d
            return (_raw_slice(nm_el, raw, line_starts).strip(), nm_el, True)
        if tag in ("identifier", "field_identifier"):
            return (_raw_slice(d, raw, line_starts).strip(), d, False)
        break
    return (None, None, False)


def _is_zero_preproc_cond(cond: ET.Element | None, raw: bytes, line_starts: list[int]) -> bool:
    if cond is None:
        return False
    s = _raw_slice(cond, raw, line_starts).strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        s = s[1:-1].strip()
    return s in _ZERO_COND_SET


def _extract_asm_template(code_el: ET.Element | None, raw: bytes, line_starts: list[int]) -> str:
    if code_el is None:
        return ""
    parts: list[str] = []

    def _walk(n: ET.Element) -> None:
        if n.tag in ("string_content", "raw_string_content"):
            parts.append(_raw_slice(n, raw, line_starts))
            return
        if n.tag == "escape_sequence":
            esc = _raw_slice(n, raw, line_starts)
            parts.append({"\\n": "\n", "\\t": "\t", "\\\\": "\\", '\\"': '"'}.get(esc, esc))
            return
        for ch in n:
            _walk(ch)

    _walk(code_el)
    return "".join(parts)


def _apply_char_masks(src: str, spans: list[tuple[int, int]], to_char: Any) -> str:
    """Mask UTF-8 byte spans in Python character space so `len(masked) == len(src)` even with UTF-8 comments."""
    if not spans:
        return src
    chars = list(src)
    n = len(chars)
    for sb, eb in spans:
        cs = max(0, min(n, to_char(sb)))
        ce = max(0, min(n, to_char(eb)))
        for k in range(cs, ce):
            if chars[k] != "\n":
                chars[k] = " "
    return "".join(chars)


def _xml_to_parsed_tu(src: str, xml_str: str) -> ParsedCudaTU:
    raw, line_starts, b2c = _pos_tables(src)
    raw_len = len(raw)
    root = ET.fromstring(_XML_CTRL_RE.sub(" ", _trim_ts_xml_doc(xml_str)))

    def to_char(boff: int) -> int:
        if not b2c:
            return boff
        return b2c[min(boff, raw_len)]

    comment_spans: list[tuple[int, int]] = []
    string_spans: list[tuple[int, int]] = []
    inactive_if0_spans: list[tuple[int, int]] = []
    helpers: list[dict[str, Any]] = []
    globals_list: list[dict[str, Any]] = []
    asms: list[dict[str, Any]] = []
    launches: list[dict[str, Any]] = []
    ns_stack: list[str] = []

    # Collect comment, string & inactive `#if 0` spans across the entire CST for exact `mask_cpp`
    for node in root.iter():
        if node.tag == "comment":
            comment_spans.append(_node_byte_span(node, line_starts, raw_len))
        elif node.tag in ("string_literal", "raw_string_literal", "char_literal"):
            string_spans.append(_node_byte_span(node, line_starts, raw_len))
        elif node.tag in ("preproc_if", "preproc_elif"):
            cond = _child_by_field(node, "condition")
            if _is_zero_preproc_cond(cond, raw, line_starts):
                alt = _child_by_field(node, "alternative")
                for ch in node:
                    if ch is cond or ch is alt:
                        continue
                    inactive_if0_spans.append(_node_byte_span(ch, line_starts, raw_len))

    def _emit_tparams(tpl_el: ET.Element | None) -> tuple[str, ...]:
        if tpl_el is None:
            return ()
        tlist = _child_by_field(tpl_el, "parameters")
        if tlist is None:
            return ()
        names: list[str] = []
        for ch in tlist:
            if ch.tag in ("parameter_declaration", "optional_parameter_declaration"):
                nm_el, _, _, _, _ = _unwrap_declarator(_child_by_field(ch, "declarator"), raw, line_starts)
                if nm_el is not None:
                    names.append(_raw_slice(nm_el, raw, line_starts).strip())
            elif ch.tag in ("type_parameter_declaration", "optional_type_parameter_declaration", "variadic_type_parameter_declaration"):
                for sub in ch:
                    if sub.tag in ("type_identifier", "identifier"):
                        names.append(_raw_slice(sub, raw, line_starts).strip())
                        break
        return tuple(names)

    def _emit_func_params(decl_el: ET.Element | None) -> list[VarDecl]:
        while decl_el is not None and decl_el.tag != "function_declarator":
            decl_el = _child_by_field(decl_el, "declarator")
        if decl_el is None:
            return []
        plist = _child_by_field(decl_el, "parameters")
        if plist is None:
            return []
        params: list[VarDecl] = []
        for p in plist:
            if p.tag not in ("parameter_declaration", "optional_parameter_declaration"):
                continue
            quals = _collect_decl_quals(p, raw, line_starts)
            btype = _extract_type_name(_child_by_field(p, "type"), raw, line_starts)
            nm_el, pd, is_r, dims, init_el = _unwrap_declarator(_child_by_field(p, "declarator"), raw, line_starts)
            if nm_el is None:
                continue
            sl, el = _node_lines(p)
            params.append(VarDecl(
                storage_quals=tuple(sorted(q for q in quals if q in ("__shared__", "extern", "static", "constexpr", "__device__"))),
                is_pointee_const=("const" in quals),
                base_type=btype,
                ptr_depth=pd,
                is_restrict=is_r,
                name=_raw_slice(nm_el, raw, line_starts).strip(),
                array_dims=dims,
                init_tokens=_node_tokens(init_el, raw, line_starts) if init_el is not None else [],
                line=sl,
                end_line=el,
                is_param=True,
            ))
        return params

    def _scan_exprs(node: ET.Element, out_items: list[Any], in_loop: bool) -> None:
        tag = node.tag
        if tag == "comment":
            return
        if tag == "gnu_asm_expression":
            sl, _ = _node_lines(node)
            is_vol = any(
                ch.tag == "gnu_asm_qualifier" and _raw_slice(ch, raw, line_starts).strip() in ("volatile", "__volatile__", "__volatile")
                for ch in node
            )
            tpl = _extract_asm_template(_child_by_field(node, "assembly_code"), raw, line_starts)
            out_el = _child_by_field(node, "output_operands")
            in_el = _child_by_field(node, "input_operands")
            clob_el = _child_by_field(node, "clobbers")
            outputs = _raw_slice(out_el, raw, line_starts) if out_el is not None else ""
            inputs = _raw_slice(in_el, raw, line_starts) if in_el is not None else ""
            clob = _raw_slice(clob_el, raw, line_starts) if clob_el is not None else ""
            asms.append({
                "line": sl,
                "is_volatile": is_vol,
                "template": tpl,
                "outputs": outputs,
                "inputs": inputs,
                "clobbers": clob,
                "in_loop": in_loop,
            })
            return
        if tag == "assignment_expression":
            lhs = _child_by_field(node, "left")
            rhs = _child_by_field(node, "right")
            if lhs is not None and rhs is not None:
                _, lhs_eb = _node_byte_span(lhs, line_starts, raw_len)
                rhs_sb, _ = _node_byte_span(rhs, line_starts, raw_len)
                between = raw[lhs_eb:rhs_sb].decode("utf-8", errors="replace")
                between_clean = re.sub(r"//[^\n]*|/\*.*?\*/", "", between, flags=re.S).strip()
                if between_clean == "=":
                    sl, _ = _node_lines(node)
                    out_items.append(AssignExpr(
                        lhs_tokens=_node_tokens(lhs, raw, line_starts),
                        rhs_tokens=_node_tokens(rhs, raw, line_starts),
                        line=sl,
                    ))
            for ch in node:
                _scan_exprs(ch, out_items, in_loop)
            return
        if tag == "call_expression":
            fn = _child_by_field(node, "function")
            args_el = _child_by_field(node, "arguments")
            sl, _ = _node_lines(node)

            # CUDA `<<<...>>>` launch
            kcfg = next((ch for ch in node if ch.tag == "kernel_call_syntax"), None)
            if kcfg is not None:
                grid = next((ch for ch in kcfg if ch.tag != "comment"), None)
                if grid is not None:
                    gtxt = _raw_slice(grid, raw, line_starts).strip()
                    dims: list[str] = [gtxt]
                    if grid.tag == "initializer_list":
                        dims = [_raw_slice(a, raw, line_starts).strip() for a in grid if a.tag != "comment"]
                    elif grid.tag == "compound_literal_expression":
                        gtype = _child_by_field(grid, "type")
                        gval = _child_by_field(grid, "value")
                        if gval is not None and (gtype is None or _raw_slice(gtype, raw, line_starts).strip() in ("", "dim3")):
                            dims = [_raw_slice(a, raw, line_starts).strip() for a in gval if a.tag != "comment"]
                    elif grid.tag == "call_expression":
                        gfn = _child_by_field(grid, "function")
                        gargs = _child_by_field(grid, "arguments")
                        if gfn is not None and _raw_slice(gfn, raw, line_starts).strip() == "dim3" and gargs is not None:
                            dims = [_raw_slice(a, raw, line_starts).strip() for a in gargs if a.tag != "comment"]
                    kline, _ = _node_lines(kcfg)
                    launches.append({"line": kline, "grid": gtxt, "grid_dims": dims})

            handled_cast = False
            if fn is not None and fn.tag == "template_function":
                tnm = _child_by_field(fn, "name")
                targs = _child_by_field(fn, "arguments")
                ck = _raw_slice(tnm, raw, line_starts).strip() if tnm is not None else ""
                if ck in ("reinterpret_cast", "static_cast", "const_cast", "dynamic_cast") and targs is not None:
                    td = next((ch for ch in targs if ch.tag == "type_descriptor"), None)
                    first_arg = next((ch for ch in args_el if ch.tag != "comment"), None) if args_el is not None else None
                    if td is not None:
                        bt, ic, pd = _unpack_type_descriptor(td, raw, line_starts)
                        out_items.append(CastExpr(
                            cast_kind=ck,
                            target_type=bt,
                            target_ptr_depth=pd,
                            target_is_const=ic,
                            arg_tokens=_node_tokens(first_arg, raw, line_starts) if first_arg is not None else [],
                            line=sl,
                        ))
                        handled_cast = True
            if not handled_cast and fn is not None:
                fnode = _child_by_field(fn, "name") if fn.tag == "template_function" else fn
                callee = re.sub(r"\s+", "", _raw_slice(fnode, raw, line_starts)) if fnode is not None else ""
                if callee:
                    call_args = [
                        _node_tokens(a, raw, line_starts)
                        for a in (args_el if args_el is not None else [])
                        if a.tag != "comment"
                    ]
                    out_items.append(CallExpr(callee=callee, args=call_args, line=sl))
                    if callee in ("ptx::mbarrier_try_wait", "ptx::mbarrier_try_wait_parity", "cuda::ptx::mbarrier_try_wait", "cuda::ptx::mbarrier_try_wait_parity"):
                        asms.append({"line": sl, "is_volatile": True, "template": callee, "clobbers": '"memory"', "in_loop": in_loop, "is_cpp_api": True})
            for ch in node:
                _scan_exprs(ch, out_items, in_loop)
            return
        if tag == "compound_statement":
            sl, _ = _node_lines(node)
            blk = ScopeBlock(kind="block", line=sl)
            _walk_children(node, blk.items, at_free_scope=False, in_loop=in_loop)
            out_items.append(blk)
            return
        for ch in node:
            _scan_exprs(ch, out_items, in_loop)

    def _emit_enum(enum_el: ET.Element, out_items: list[Any]) -> None:
        body = _child_by_field(enum_el, "body")
        if body is None:
            return
        nm_el = _child_by_field(enum_el, "name")
        ename = _raw_slice(nm_el, raw, line_starts).strip() if nm_el is not None else None
        eitems: list[EnumItem] = []
        for ch in body:
            if ch.tag != "enumerator":
                continue
            inm = _child_by_field(ch, "name")
            ival = _child_by_field(ch, "value")
            if inm is None:
                continue
            iln, _ = _node_lines(ch)
            eitems.append(EnumItem(
                name=_raw_slice(inm, raw, line_starts).strip(),
                expr_tokens=_node_tokens(ival, raw, line_starts) if ival is not None else None,
                line=iln,
            ))
        sl, _ = _node_lines(enum_el)
        out_items.append(EnumDecl(name=ename, items=eitems, line=sl))

    def _handle_decl(node: ET.Element, out_items: list[Any], at_free_scope: bool, in_loop: bool) -> None:
        quals = _collect_decl_quals(node, raw, line_starts)
        tnode = _child_by_field(node, "type")
        if tnode is not None:
            if tnode.tag == "enum_specifier":
                _emit_enum(tnode, out_items)
            elif tnode.tag in ("struct_specifier", "class_specifier", "union_specifier"):
                body = _child_by_field(tnode, "body")
                if body is not None:
                    nm = _child_by_field(tnode, "name")
                    sl, _ = _node_lines(tnode)
                    rblk = ScopeBlock(kind="record", name=_raw_slice(nm, raw, line_starts).strip() if nm is not None else None, line=sl)
                    _walk_children(body, rblk.items, at_free_scope=False, in_loop=False)
                    out_items.append(rblk)

        btype = _extract_type_name(tnode, raw, line_starts)
        sl, el = _node_lines(node)
        storage_q = tuple(sorted(q for q in quals if q in ("__shared__", "extern", "static", "constexpr", "__device__")))
        has_ce = ("constexpr" in quals or "consteval" in quals)
        has_c = ("const" in quals)

        # Pair `declarator` with immediately-following `default_value` for `field_declaration` (`R = 5, C = 13;`)
        children = list(node)
        i = 0
        while i < len(children):
            ch = children[i]
            if ch.attrib.get("field") != "declarator":
                i += 1
                continue
            def_val: ET.Element | None = None
            if i + 1 < len(children) and children[i + 1].attrib.get("field") == "default_value":
                def_val = children[i + 1]
                i += 2
            else:
                i += 1

            if _has_func_declarator(ch):
                if at_free_scope and "__global__" not in quals and "extern" not in quals and (
                    quals & {"__device__", "__forceinline__", "inline", "static"}
                ):
                    fn_name, nm_el, is_meth = _extract_func_name(ch, raw, line_starts)
                    if fn_name and nm_el is not None and not is_meth and fn_name not in _HELPER_EXCLUDED:
                        nsb, neb = _node_byte_span(nm_el, line_starts, raw_len)
                        helpers.append({
                            "name": fn_name, "line": _node_lines(ch)[0], "kind": "fwd_decl",
                            "name_start": to_char(nsb), "name_end": to_char(neb),
                        })
                continue

            nm_el, pd, is_r, dims, init_el = _unwrap_declarator(ch, raw, line_starts)
            if init_el is None and def_val is not None:
                init_el = def_val
            if nm_el is None:
                continue
            vname = _raw_slice(nm_el, raw, line_starts).strip()
            init_toks = _node_tokens(init_el, raw, line_starts) if init_el is not None else []
            if (has_ce or has_c) and pd == 0 and not dims and init_el is not None and btype in _INT_BASE_TYPES:
                out_items.append(ConstDecl(name=vname, expr_tokens=init_toks, line=sl))
            else:
                out_items.append(VarDecl(
                    storage_quals=storage_q,
                    is_pointee_const=has_c,
                    base_type=btype,
                    ptr_depth=pd,
                    is_restrict=is_r,
                    name=vname,
                    array_dims=dims,
                    init_tokens=init_toks,
                    line=sl,
                    end_line=el,
                    is_param=False,
                ))
            if init_el is not None:
                _scan_exprs(init_el, out_items, in_loop)

    def _handle_node(node: ET.Element, tpl_el: ET.Element | None, out_items: list[Any], at_free_scope: bool, in_loop: bool) -> None:
        tag = node.tag
        if tag == "comment":
            return
        if tag in ("preproc_if", "preproc_elif"):
            cond = _child_by_field(node, "condition")
            alt = _child_by_field(node, "alternative")
            if _is_zero_preproc_cond(cond, raw, line_starts):
                if alt is not None:
                    _handle_node(alt, None, out_items, at_free_scope, in_loop)
                return
            for ch in node:
                if ch is cond:
                    continue
                _handle_node(ch, None, out_items, at_free_scope, in_loop)
            return
        if tag in ("preproc_ifdef", "preproc_else"):
            for ch in node:
                _handle_node(ch, None, out_items, at_free_scope, in_loop)
            return
        if tag == "preproc_def":
            nm = _child_by_field(node, "name")
            val = _child_by_field(node, "value")
            if nm is not None and val is not None:
                sl, _ = _node_lines(node)
                expr_toks: list[Tok] = []
                raw_val = _raw_slice(val, raw, line_starts)
                raw_val = re.sub(r"\\\r?\n", " ", raw_val)
                raw_val = re.sub(r"/\*.*?\*/", " ", raw_val, flags=re.S)
                raw_val = re.sub(r"//[^\n]*", "", raw_val)
                _lex_anon_text(raw_val, sl, expr_toks)
                out_items.append(DefineDecl(name=_raw_slice(nm, raw, line_starts).strip(), expr_tokens=expr_toks, line=sl))
            return
        if tag in ("preproc_include", "preproc_function_def", "preproc_call"):
            return
        if tag == "template_declaration":
            for ch in node:
                if ch.tag == "template_parameter_list":
                    continue
                _handle_node(ch, node, out_items, at_free_scope, in_loop)
            return
        if tag == "namespace_definition":
            body = _child_by_field(node, "body")
            if body is not None:
                nm = _child_by_field(node, "name")
                ns_name = _raw_slice(nm, raw, line_starts).strip() if nm is not None else None
                sl, _ = _node_lines(node)
                nblk = ScopeBlock(kind="namespace", name=ns_name, line=sl)
                ns_stack.append(ns_name or "(anonymous namespace)")
                try:
                    _walk_children(body, nblk.items, at_free_scope=at_free_scope, in_loop=False)
                finally:
                    ns_stack.pop()
                out_items.append(nblk)
            return
        if tag == "linkage_specification":
            body = _child_by_field(node, "body")
            if body is not None:
                if body.tag == "declaration_list":
                    _walk_children(body, out_items, at_free_scope=False, in_loop=False)
                else:
                    _handle_node(body, None, out_items, at_free_scope=False, in_loop=False)
            return
        if tag in ("struct_specifier", "class_specifier", "union_specifier"):
            body = _child_by_field(node, "body")
            if body is not None:
                nm = _child_by_field(node, "name")
                sl, _ = _node_lines(node)
                rblk = ScopeBlock(
                    kind="record",
                    name=_raw_slice(nm, raw, line_starts).strip() if nm is not None else None,
                    template_params=_emit_tparams(tpl_el),
                    line=sl,
                )
                _walk_children(body, rblk.items, at_free_scope=False, in_loop=False)
                out_items.append(rblk)
            return
        if tag == "alias_declaration":
            nm = _child_by_field(node, "name")
            td = _child_by_field(node, "type")
            if nm is not None and td is not None:
                bt, ic, pd = _unpack_type_descriptor(td, raw, line_starts)
                sl, _ = _node_lines(node)
                out_items.append(TypeAliasDecl(name=_raw_slice(nm, raw, line_starts).strip(), target_type=bt, is_const=ic, ptr_depth=pd, line=sl))
            return
        if tag == "type_definition":
            quals = _collect_decl_quals(node, raw, line_starts)
            bt = _extract_type_name(_child_by_field(node, "type"), raw, line_starts)
            sl, _ = _node_lines(node)
            for decl_ch in _children_by_field(node, "declarator"):
                nm_el, pd, _, _, _ = _unwrap_declarator(decl_ch, raw, line_starts)
                if nm_el is not None and bt:
                    out_items.append(TypeAliasDecl(name=_raw_slice(nm_el, raw, line_starts).strip(), target_type=bt, is_const=("const" in quals), ptr_depth=pd, line=sl))
            return
        if tag == "enum_specifier":
            _emit_enum(node, out_items)
            return
        if tag == "function_definition":
            quals = _collect_decl_quals(node, raw, line_starts)
            decl_el = _child_by_field(node, "declarator")
            body = _child_by_field(node, "body")
            fn_name, nm_el, is_meth = _extract_func_name(decl_el, raw, line_starts)
            sl, el = _node_lines(node)
            fn_params = _emit_func_params(decl_el)
            if "__global__" in quals and fn_name:
                qname = "::".join([*ns_stack, fn_name]) if ns_stack else fn_name
                cr_params = [
                    p.name for p in fn_params
                    if p.ptr_depth > 0 and p.is_pointee_const and p.is_restrict
                ]
                globals_list.append({
                    "name": fn_name,
                    "qual_name": qname,
                    "line": sl,
                    "end_line": el,
                    "const_restrict_params": cr_params,
                })
            elif (
                at_free_scope and fn_name and nm_el is not None and body is not None
                and not is_meth and "__global__" not in quals and "extern" not in quals
                and (quals & {"__device__", "__forceinline__", "inline", "static"})
                and fn_name not in _HELPER_EXCLUDED
            ):
                outer = tpl_el if tpl_el is not None else node
                dsb, _ = _node_byte_span(outer, line_starts, raw_len)
                bsb, beb = _node_byte_span(body, line_starts, raw_len)
                nsb, neb = _node_byte_span(nm_el, line_starts, raw_len)
                helpers.append({
                    "name": fn_name, "line": _node_lines(nm_el)[0], "kind": "def",
                    "def_start": to_char(dsb), "body_start": to_char(bsb), "body_end": to_char(beb),
                    "name_start": to_char(nsb), "name_end": to_char(neb),
                })
            fblk = ScopeBlock(
                kind="function",
                name=fn_name,
                template_params=_emit_tparams(tpl_el),
                params=fn_params,
                line=sl,
            )
            if body is not None:
                _walk_children(body, fblk.items, at_free_scope=False, in_loop=False)
            out_items.append(fblk)
            return
        if tag in ("declaration", "field_declaration"):
            _handle_decl(node, out_items, at_free_scope, in_loop)
            return
        if tag == "compound_statement":
            sl, _ = _node_lines(node)
            blk = ScopeBlock(kind="block", line=sl)
            _walk_children(node, blk.items, at_free_scope=False, in_loop=in_loop)
            out_items.append(blk)
            return
        if tag in ("while_statement", "do_statement", "for_statement", "for_range_loop"):
            for ch in node:
                _handle_node(ch, None, out_items, False, True)
            return
        if tag in ("if_statement", "else_clause", "switch_statement", "case_statement",
                   "labeled_statement", "try_statement", "catch_clause", "condition_clause"):
            for ch in node:
                _handle_node(ch, None, out_items, False, in_loop)
            return
        _scan_exprs(node, out_items, in_loop)

    def _walk_children(parent: ET.Element, out_items: list[Any], at_free_scope: bool, in_loop: bool) -> None:
        for ch in parent:
            _handle_node(ch, None, out_items, at_free_scope, in_loop)

    tu = ScopeBlock(kind="tu", line=1)
    _walk_children(root, tu.items, at_free_scope=True, in_loop=False)
    return ParsedCudaTU(
        tu=tu,
        masked_no_str=_apply_char_masks(src, comment_spans + string_spans + inactive_if0_spans, to_char),
        masked_comments_only=_apply_char_masks(src, comment_spans + inactive_if0_spans, to_char),
        helpers=helpers,
        globals=globals_list,
        asms=asms,
        launches=launches,
    )


def prefetch_cuda_asts(sources: list[str]) -> None:
    """Batch-parse all uncached CUDA sources in a single `tree-sitter parse --xml` invocation."""
    missing_keys: list[str] = []
    missing_srcs: list[str] = []
    seen_batch: set[str] = set()
    for src in sources:
        key = hashlib.sha256(src.encode("utf-8", errors="replace")).hexdigest()
        if key not in _AST_CACHE and key not in seen_batch:
            seen_batch.add(key)
            missing_keys.append(key)
            missing_srcs.append(src)
    if not missing_srcs:
        return
    xml_docs = _run_tree_sitter_xml_batch(missing_srcs)
    for key, src, xdoc in zip(missing_keys, missing_srcs, xml_docs, strict=True):
        _AST_CACHE[key] = _xml_to_parsed_tu(src, xdoc)


def parse_cuda_source(src: str) -> ParsedCudaTU:
    """Return cached `ParsedCudaTU` parsed by `tree-sitter` (`host -> docker`)."""
    key = hashlib.sha256(src.encode("utf-8", errors="replace")).hexdigest()
    hit = _AST_CACHE.get(key)
    if hit is not None:
        return hit
    prefetch_cuda_asts([src])
    return _AST_CACHE[key]


def parse_cpp_tu(src: str) -> ScopeBlock:
    return parse_cuda_source(src).tu


def mask_cpp(src: str, *, mask_strings: bool = True) -> str:
    """Mask C++/CUDA comments (and optionally strings/raw-strings/chars) using `tree-sitter-cuda`."""
    parsed = parse_cuda_source(src)
    return parsed.masked_no_str if mask_strings else parsed.masked_comments_only


# ---------------------------------------------------------------------------
# Token-slice helpers + conservative integer interval constexpr evaluator
# ---------------------------------------------------------------------------

def _find_matching(toks: list[Tok], open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for k in range(open_idx, len(toks)):
        if toks[k].kind == "OP":
            if toks[k].text == open_ch:
                depth += 1
            elif toks[k].text == close_ch:
                depth -= 1
                if depth == 0:
                    return k
    return len(toks)


def _find_matching_angle(toks: list[Tok], open_idx: int) -> int:
    depth = 0
    p_depth = 0
    for k in range(open_idx, len(toks)):
        t = toks[k]
        if t.kind == "OP":
            if t.text == "(":
                p_depth += 1
            elif t.text == ")":
                p_depth = max(0, p_depth - 1)
            elif p_depth == 0:
                if t.text == "<":
                    depth += 1
                elif t.text == ">":
                    depth -= 1
                    if depth == 0:
                        return k
                elif t.text == ">>":
                    depth -= 2
                    if depth <= 0:
                        return k
                elif t.text in (";", "{", "}"):
                    return -1
    return -1


def _parse_type_head(toks: list[Tok], start: int) -> tuple[tuple[str, ...], bool, str, int] | None:
    """Extract `(quals, is_const, base_type, next_idx)` from a `sizeof(...)` inner token slice."""
    n = len(toks)
    i = start
    is_const = False
    while i < n and toks[i].kind == "ID" and toks[i].text in ("const", "volatile", "struct", "class", "typename"):
        if toks[i].text == "const":
            is_const = True
        i += 1
    if i >= n or toks[i].kind != "ID":
        return None
    parts = [toks[i].text]
    i += 1
    while i + 1 < n and toks[i].kind == "OP" and toks[i].text == "::" and toks[i + 1].kind == "ID":
        parts.extend(("::", toks[i + 1].text))
        i += 2
    if i < n and toks[i].kind == "ID" and parts == ["unsigned"] and toks[i].text in ("int", "long", "short", "char"):
        parts = [f"unsigned {toks[i].text}"]
        i += 1
    return ((), is_const, "".join(parts), i)


def union_bounds(a: IntBounds | None, b: IntBounds | None) -> IntBounds | None:
    if a is None or b is None:
        return None
    return (min(a[0], b[0]), max(a[1], b[1]))


def eval_int_bounds_tokens(
    tokens: list[Tok],
    const_env: dict[str, IntBounds | None] | None = None,
    type_aliases: dict[str, tuple[str, bool, int]] | None = None,
) -> IntBounds | None:
    """Evaluate a conservative integer interval `(lo, hi)` over a token slice (fail-closed -> None)."""
    if not tokens:
        return None
    env = const_env or {}
    aliases = type_aliases or {}
    idx = 0
    n = len(tokens)

    def peek() -> Tok | None:
        return tokens[idx] if idx < n else None

    def consume() -> Tok:
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def is_op(op: str) -> bool:
        t = peek()
        return t is not None and t.kind == "OP" and t.text == op

    def exact(b: IntBounds | None) -> int | None:
        return b[0] if (b is not None and b[0] == b[1]) else None

    def parse_ternary() -> IntBounds | None:
        cond = parse_lor()
        if is_op("?"):
            consume()
            t_val = parse_ternary()
            if not is_op(":"):
                return None
            consume()
            f_val = parse_ternary()
            ce = exact(cond)
            if ce is not None:
                return t_val if ce != 0 else f_val
            return union_bounds(t_val, f_val)
        return cond

    def parse_lor() -> IntBounds | None:
        left = parse_land()
        while is_op("||"):
            consume()
            right = parse_land()
            le, re_ = exact(left), exact(right)
            left = (1 if (le or re_) else 0, 1 if (le or re_) else 0) if (le is not None and re_ is not None) else None
        return left

    def parse_land() -> IntBounds | None:
        left = parse_bitor()
        while is_op("&&"):
            consume()
            right = parse_bitor()
            le, re_ = exact(left), exact(right)
            left = (1 if (le and re_) else 0, 1 if (le and re_) else 0) if (le is not None and re_ is not None) else None
        return left

    def parse_bitor() -> IntBounds | None:
        left = parse_bitxor()
        while is_op("|"):
            consume()
            right = parse_bitxor()
            le, re_ = exact(left), exact(right)
            left = (le | re_, le | re_) if (le is not None and re_ is not None) else None
        return left

    def parse_bitxor() -> IntBounds | None:
        left = parse_bitand()
        while is_op("^"):
            consume()
            right = parse_bitand()
            le, re_ = exact(left), exact(right)
            left = (le ^ re_, le ^ re_) if (le is not None and re_ is not None) else None
        return left

    def parse_bitand() -> IntBounds | None:
        left = parse_eq()
        while is_op("&"):
            consume()
            right = parse_eq()
            le, re_ = exact(left), exact(right)
            left = (le & re_, le & re_) if (le is not None and re_ is not None) else None
        return left

    def parse_eq() -> IntBounds | None:
        left = parse_rel()
        while is_op("==") or is_op("!="):
            op = consume().text
            right = parse_rel()
            le, re_ = exact(left), exact(right)
            if le is not None and re_ is not None:
                v = int((le == re_) if op == "==" else (le != re_))
                left = (v, v)
            else:
                left = None
        return left

    def parse_rel() -> IntBounds | None:
        left = parse_shift()
        while is_op("<") or is_op("<=") or is_op(">") or is_op(">="):
            op = consume().text
            right = parse_shift()
            le, re_ = exact(left), exact(right)
            if le is not None and re_ is not None:
                v = int(le < re_ if op == "<" else le <= re_ if op == "<=" else le > re_ if op == ">" else le >= re_)
                left = (v, v)
            else:
                left = None
        return left

    def parse_shift() -> IntBounds | None:
        left = parse_add()
        while is_op("<<") or is_op(">>"):
            op = consume().text
            right = parse_add()
            if left is not None and right is not None and 0 <= right[0] <= right[1] <= 30 and left[0] >= 0:
                left = (left[0] << right[0], left[1] << right[1]) if op == "<<" else (left[0] >> right[1], left[1] >> right[0])
            else:
                left = None
        return left

    def parse_add() -> IntBounds | None:
        left = parse_mul()
        while is_op("+") or is_op("-"):
            op = consume().text
            right = parse_mul()
            if left is not None and right is not None:
                left = (left[0] + right[0], left[1] + right[1]) if op == "+" else (left[0] - right[1], left[1] - right[0])
            else:
                left = None
        return left

    def parse_mul() -> IntBounds | None:
        left = parse_unary()
        while is_op("*") or is_op("/") or is_op("%"):
            op = consume().text
            right = parse_unary()
            if left is not None and right is not None:
                if op == "*":
                    prods = (left[0] * right[0], left[0] * right[1], left[1] * right[0], left[1] * right[1])
                    left = (min(prods), max(prods))
                elif op == "/" and right[0] > 0 and left[0] >= 0:
                    left = (left[0] // right[1], left[1] // right[0])
                elif op == "%" and right[0] > 0 and left[0] >= 0:
                    le, re_ = exact(left), exact(right)
                    left = (le % re_, le % re_) if (le is not None and re_ is not None) else (0, right[1] - 1)
                else:
                    left = None
            else:
                left = None
        return left

    def parse_unary() -> IntBounds | None:
        if is_op("+") or is_op("-") or is_op("~") or is_op("!"):
            op = consume().text
            val = parse_unary()
            if val is None:
                return None
            if op == "+":
                return val
            if op == "-":
                return (-val[1], -val[0])
            ve = exact(val)
            return None if ve is None else ((~ve, ~ve) if op == "~" else (int(ve == 0), int(ve == 0)))
        return parse_primary()

    def parse_primary() -> IntBounds | None:
        nonlocal idx
        t = peek()
        if t is None:
            return None
        if t.kind == "NUM":
            consume()
            raw_num = t.text.replace("'", "").rstrip("uUlL")
            try:
                v = int(raw_num, 8) if (len(raw_num) > 1 and raw_num[0] == "0" and raw_num[1].isdigit()) else int(raw_num, 0)
            except ValueError:
                return None
            return (v, v)
        if t.kind == "ID":
            if t.text == "sizeof" and idx + 1 < n and tokens[idx + 1].kind == "OP" and tokens[idx + 1].text == "(":
                end_p = _find_matching(tokens, idx + 1, "(", ")")
                inner = tokens[idx + 2 : end_p]
                idx = end_p + 1
                head = _parse_type_head(inner, 0)
                if head is not None:
                    _, _, tname, nxt = head
                    rest_sz = inner[nxt:]
                    arr_mult: IntBounds = (1, 1)
                    k_sz = 0
                    has_ptr = False
                    while k_sz < len(rest_sz):
                        if rest_sz[k_sz].kind == "OP" and rest_sz[k_sz].text == "*":
                            has_ptr = True
                            k_sz += 1
                        elif rest_sz[k_sz].kind == "OP" and rest_sz[k_sz].text == "[":
                            end_b = _find_matching(rest_sz, k_sz, "[", "]")
                            dim_b = eval_int_bounds_tokens(rest_sz[k_sz + 1 : end_b], env, aliases)
                            if dim_b is None or dim_b[0] < 0:
                                return None
                            arr_mult = (arr_mult[0] * dim_b[0], arr_mult[1] * dim_b[1])
                            k_sz = end_b + 1
                        else:
                            k_sz += 1
                    if has_ptr:
                        return (8 * arr_mult[0], 8 * arr_mult[1])
                    if tname in aliases:
                        tname, _, a_ptr = aliases[tname]
                        if a_ptr > 0:
                            return (8 * arr_mult[0], 8 * arr_mult[1])
                    sz = _SIZEOF_TYPES.get(tname)
                    if sz is not None:
                        return (sz * arr_mult[0], sz * arr_mult[1])
                return None
            if t.text == "static_cast" and idx + 1 < n and tokens[idx + 1].kind == "OP" and tokens[idx + 1].text == "<":
                end_a = _find_matching_angle(tokens, idx + 1)
                if end_a != -1 and end_a + 1 < n and tokens[end_a + 1].kind == "OP" and tokens[end_a + 1].text == "(":
                    idx = end_a + 2
                    inner = parse_ternary()
                    if not is_op(")"):
                        return None
                    consume()
                    return inner
                return None
            consume()
            parts = [t.text]
            while is_op("::") and idx + 1 < n and tokens[idx + 1].kind == "ID":
                consume()
                parts.extend(("::", consume().text))
            qname = "".join(parts)
            if qname == "true":
                return (1, 1)
            if qname == "false":
                return (0, 0)
            return env.get(qname)
        if is_op("("):
            close_p = _find_matching(tokens, idx, "(", ")")
            if close_p > idx + 1 and close_p + 1 < n:
                cast_toks = tokens[idx + 1 : close_p]
                nxt_tok = tokens[close_p + 1]
                if (
                    all(ct.kind == "ID" or (ct.kind == "OP" and ct.text == "::") for ct in cast_toks)
                    and not any(ct.text in env for ct in cast_toks if ct.kind == "ID")
                    and (nxt_tok.kind in ("ID", "NUM") or (nxt_tok.kind == "OP" and nxt_tok.text in ("(", "+", "-", "~", "!")))
                ):
                    _ct_quals = {"const", "volatile", "unsigned", "signed", "long", "short"}
                    _known_t = _INT_BASE_TYPES | set(_SIZEOF_TYPES) | set(aliases)
                    _ct_names = [ct.text for ct in cast_toks if ct.kind == "ID" and ct.text not in _ct_quals]
                    _ct_qname = "::".join(_ct_names) if _ct_names else ""
                    _is_known_type = (
                        (not _ct_names and any(ct.text in {"unsigned", "signed", "long", "short"} for ct in cast_toks))
                        or (_ct_qname in _known_t)
                        or (len(_ct_names) == 1 and _ct_names[0] in _known_t)
                    )
                    if _is_known_type:
                        idx = close_p + 1
                        return parse_unary()
            consume()
            inner = parse_ternary()
            if not is_op(")"):
                return None
            consume()
            return inner
        return None

    res = parse_ternary()
    return res if idx == n else None


def tokens_to_compact_str(toks: list[Tok]) -> str:
    """Format a token list back into clean readable C++ text (for error buffer labels)."""
    if not toks:
        return ""
    out: list[str] = []
    no_space_before = {")", "]", ",", ";", "::", ".", "->"}
    no_space_after = {"(", "[", "::", ".", "->"}
    for i, t in enumerate(toks):
        if i > 0:
            prev = toks[i - 1]
            if t.text not in no_space_before and prev.text not in no_space_after:
                if not (t.text == "(" and prev.kind == "ID"):
                    out.append(" ")
        out.append(t.text)
    return "".join(out)

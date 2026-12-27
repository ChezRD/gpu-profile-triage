"""C++/CUDA lexical masking, balanced-delimiter, and helper-signature parsing utilities."""
from __future__ import annotations

import re

_HELPER_QUAL_RE = re.compile(r"\b(?:__device__|__forceinline__|inline|static)\b")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_CPP_NON_FUNC_NAMES = frozenset({
    "if", "else", "for", "while", "do", "switch", "case", "catch", "try",
    "return", "sizeof", "alignof", "decltype", "static_assert", "noexcept",
    "requires", "defined", "main", "__launch_bounds__", "alignas", "__align__",
    "__attribute__", "asm", "__asm__", "volatile", "const", "constexpr",
    "struct", "class", "union", "enum", "namespace", "typedef", "using",
})

def _mask_cpp_comments_and_strings(src: str) -> str:
    """Replace C++/CUDA comments and string/char literals with spaces while preserving length & newlines."""
    n = len(src)
    out = list(src)
    i = 0
    while i < n:
        ch = src[i]
        # Line comment //
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        # Raw string literal R"delim(...)delim"
        if ch == "R" and i + 1 < n and src[i + 1] == '"' and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            j = i + 2
            while j < n and src[j] != "(" and src[j] not in " \t\r\n)\\":
                j += 1
            if j < n and src[j] == "(":
                delim = src[i + 2 : j]
                end_seq = ")" + delim + '"'
                end_pos = src.find(end_seq, j + 1)
                stop = (end_pos + len(end_seq)) if end_pos != -1 else n
                for k in range(i, stop):
                    if out[k] != "\n":
                        out[k] = " "
                i = stop
                continue
        # Normal string or char literal
        if ch in ('"', "'"):
            quote = ch
            out[i] = " "
            i += 1
            while i < n:
                c2 = src[i]
                if c2 == "\\" and i + 1 < n:
                    if out[i] != "\n":
                        out[i] = " "
                    if out[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if c2 == quote:
                    out[i] = " "
                    i += 1
                    break
                if c2 != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def _mask_cpp_comments_only(src: str) -> str:
    """Replace C++/CUDA `//` and `/* ... */` comments with spaces while preserving string literals, length, and newlines."""
    n = len(src)
    out = list(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        i += 1
    return "".join(out)


def _strip_pp_lines_same_len(masked: str) -> str:
    """Mask preprocessor directive logical lines (`#...` incl. `\\` continuations) with spaces preserving offsets."""
    n = len(masked)
    out = list(masked)
    i = 0
    while i < n:
        line_start = i
        while i < n and masked[i] in " \t":
            i += 1
        if i < n and masked[i] == "#":
            # Mask until end of logical line (following trailing backslash continuations)
            while i < n:
                nl = masked.find("\n", i)
                end_ln = n if nl == -1 else nl
                # Check if line ends with backslash before optional spaces/CR
                k = end_ln - 1
                while k >= i and masked[k] in " \t\r":
                    k -= 1
                cont = (k >= i and masked[k] == "\\")
                for p in range(line_start, end_ln):
                    if out[p] != "\n":
                        out[p] = " "
                if nl == -1:
                    i = n
                    break
                i = nl + 1
                line_start = i
                if not cont:
                    break
            continue
        nl = masked.find("\n", i)
        if nl == -1:
            break
        i = nl + 1
    return "".join(out)


def _has_top_level_assign(s: str) -> bool:
    """Return True if `s` contains `=` outside balanced `(...)` and `<...>` (and not `==`, `!=`, `<=`, `>=`)."""
    p_depth = 0
    a_depth = 0
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "<":
            a_depth += 1
        elif ch == ">":
            a_depth = max(0, a_depth - 1)
        elif ch == "=" and p_depth == 0 and a_depth == 0:
            prev_c = s[i - 1] if i > 0 else ""
            next_c = s[i + 1] if i + 1 < n else ""
            if prev_c not in ("=", "!", "<", ">") and next_c != "=":
                return True
        i += 1
    return False


def _strip_leading_template(s: str) -> str:
    """Strip leading `template <...>` clauses from `s`."""
    cur = s.lstrip()
    while cur.startswith("template"):
        rest = cur[len("template") :].lstrip()
        if not rest.startswith("<"):
            break
        depth = 0
        end_idx = -1
        for idx, ch in enumerate(rest):
            if ch == "<":
                depth += 1
            elif ch == ">":
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break
        if end_idx == -1:
            break
        cur = rest[end_idx + 1 :].lstrip()
    return cur


def _parse_candidate_helper_sig(header: str, base_offset: int) -> tuple[str, int, int] | None:
    """Parse a top-level/namespace header before `{` or `;`. Returns `(name, abs_name_start, abs_name_end)` or None."""
    h = header.rstrip()
    if not h or "##" in h:
        return None
    # Strip optional trailing qualifiers (`const`, `volatile`, `noexcept`, `noexcept(...)`, `-> RetType`)
    # First strip trailing `-> RetType` only if outside parens
    # Walk backwards to strip trailing `const`/`volatile`/`override`/`final`/`noexcept(...)`
    while True:
        prev_h = h
        h = re.sub(r"\s+\b(?:const|volatile|override|final|noexcept)\b\s*$", "", h)
        # Strip trailing `noexcept(...)`
        m_ne = re.search(r"\bnoexcept\s*\([^()]*\)\s*$", h)
        if m_ne:
            h = h[: m_ne.start()].rstrip()
        if h == prev_h:
            break
    if not h.endswith(")"):
        return None
    # Match closing `)` back to opening `(`
    depth = 0
    param_open = -1
    for idx in range(len(h) - 1, -1, -1):
        ch = h[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                param_open = idx
                break
    if param_open <= 0:
        return None
    before_params = h[:param_open].rstrip()
    # Handle explicit template specialization `foo<4>(...)`
    if before_params.endswith(">"):
        adepth = 0
        a_open = -1
        for idx in range(len(before_params) - 1, -1, -1):
            ch = before_params[idx]
            if ch == ">":
                adepth += 1
            elif ch == "<":
                adepth -= 1
                if adepth == 0:
                    a_open = idx
                    break
        if a_open > 0:
            before_params = before_params[:a_open].rstrip()
    m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", before_params)
    if not m_name:
        return None
    name = m_name.group(1)
    if name in _CPP_NON_FUNC_NAMES:
        return None
    prefix = before_params[: m_name.start()]
    prefix_r = prefix.rstrip()
    # Skip out-of-line member methods (`Class::foo`), destructors (`~foo`), operator overloads
    if prefix_r.endswith("::") or prefix_r.endswith("~"):
        return None
    if re.search(r"\boperator\s*$", prefix_r):
        return None
    # Skip global kernels, extern FFI symbols, lambdas/var initializers
    if re.search(r"\b(?:__global__|extern)\b", prefix):
        return None
    if _has_top_level_assign(prefix):
        return None
    # Must be a helper specifier (`__device__`, `__forceinline__`, `inline`, `static`)
    if not _HELPER_QUAL_RE.search(prefix):
        return None
    # Reject record/enum definitions masquerading somehow
    after_tpl = _strip_leading_template(prefix)
    if re.match(r"^(?:namespace|struct|class|union|enum)\b", after_tpl):
        # Could be `static __device__ struct Foo fn(...)` (already starts with static), NOT `struct Foo {`
        return None
    return (name, base_offset + m_name.start(), base_offset + m_name.end())


def _mask_cpp_comments_only(src: str) -> str:
    """Replace // and /* ... */ comments with spaces while preserving string literals, offsets, and newlines."""
    n = len(src)
    out = list(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        i += 1
    return "".join(out)


def _extract_balanced_paren(src: str, open_idx: int) -> int:
    """Return index of matching `)` for `(` at `open_idx`, skipping strings; -1 if unbalanced."""
    n = len(src)
    depth = 0
    i = open_idx
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_asm_sections(inner: str) -> list[str]:
    """Split extended asm(...) body on top-level `:` separators (ignoring colons inside strings/parens)."""
    sections: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch in ('"', "'"):
            q = ch
            cur.append(ch)
            i += 1
            while i < n:
                cur.append(inner[i])
                if inner[i] == "\\" and i + 1 < n:
                    i += 1
                    cur.append(inner[i])
                    i += 1
                    continue
                if inner[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == ":" and depth == 0:
            sections.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    sections.append("".join(cur))
    return sections


def _strip_block_comments_preserve_lines(src: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")
    return re.sub(r"/\*.*?\*/", _repl, src, flags=re.S)


def _split_launch_top_level(cfg: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in cfg:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


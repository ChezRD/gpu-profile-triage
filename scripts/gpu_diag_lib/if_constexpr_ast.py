"""Static scanner for unbraced `if constexpr` / `else` bodies that trigger NVCC loop deletion (`NVCC-01`).

CUDA 12.8..13.5 silently delete a loop opened by `#pragma unroll` / `#pragma nounroll` when it
immediately follows a discarded `if constexpr` (or `else`) whose body is an unbraced loop or
switch containing a `{...}` block (or an unbraced `if` wrapping one). CUDA 12.2..12.3 delete
any immediately following statement after an unbraced discarded `if constexpr`.
Wrapping the `if constexpr` / `else` body in `{ ... }` prevents the miscompilation completely.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_BLANK_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/"
    r'|R"([^\s()\\]{0,16})\(.*?\)\1"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|(?:(?<![0-9A-Za-z_])|\b(?:u8|[uUL]))'(?:\\.|[^'\\\n])+'",
    flags=re.DOTALL,
)
_WORD_RE = re.compile(r"[A-Za-z_]\w*")
_IF_CONSTEXPR_RE = re.compile(r"\bif\s+constexpr\b")
_IF_CONSTEXPR_OK_RE = re.compile(r"NVCC_IF_CONSTEXPR_OK\s*\([^)]*reason\s*=", re.IGNORECASE)


def _blank(text: str) -> str:
    """Replace comments, strings, and character literals with spaces, preserving newlines."""
    return _BLANK_RE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def _at_bol(t: str, i: int) -> bool:
    """Return True if only horizontal whitespace precedes offset `i` on its line."""
    bol = t.rfind("\n", 0, i) + 1
    return t[bol:i].strip() == ""


def _skip(t: str, i: int) -> int:
    """Advance past whitespace and preprocessor directive lines."""
    n = len(t)
    while i < n:
        if t[i].isspace():
            i += 1
        elif t[i] == "#" and _at_bol(t, i):
            while i < n:
                end = t.find("\n", i)
                if end < 0:
                    return n
                cont = t[i:end].rstrip("\r").endswith("\\")
                i = end + 1
                if not cont:
                    break
        else:
            break
    return i


def _closing(t: str, i: int) -> int:
    """Advance past the bracket matching the opening bracket at offset `i`."""
    n = len(t)
    depth = 0
    while i < n:
        depth += (t[i] in "([{") - (t[i] in ")]}")
        i += 1
        if depth == 0:
            break
    return i


def _word(t: str, i: int) -> str:
    m = _WORD_RE.match(t, i)
    return m[0] if m else ""


def _head(t: str, i: int) -> int:
    """Advance past the parenthesized header of `for (...)`, `if constexpr (...)`, etc."""
    lp = t.find("(", i)
    if lp < 0:
        return len(t)
    return _closing(t, lp)


def _statement(t: str, i: int) -> int:
    """Advance past the single C++ statement starting at offset `i`."""
    n = len(t)
    i = _skip(t, i)
    if i >= n or t[i] == "}":
        return i
    if t[i] == "{":
        return _closing(t, i)
    w = _word(t, i)
    if w in ("for", "while", "switch"):
        return _statement(t, _head(t, i))
    if w == "if":
        end = _statement(t, _head(t, i))
        after = _skip(t, end)
        return _statement(t, after + 4) if _word(t, after) == "else" else end
    if w == "do":
        i = _statement(t, i + 2)
    while i < n and t[i] not in ";}":
        i = _closing(t, i) if t[i] in "([{" else i + 1
    return i + 1 if i < n and t[i] == ";" else i


def _risky(t: str, i: int) -> bool:
    """Return True if offset `i` begins an unbraced loop/switch holding `{...}`, or an `if` wrapping one."""
    i = _skip(t, i)
    w = _word(t, i)
    if w in ("for", "while", "switch", "do"):
        return "{" in t[i : _statement(t, i)]
    if w == "if":
        lp = t.find("(", i)
        if lp >= 0 and "constexpr" not in t[i:lp]:
            body = _closing(t, lp)
            if _risky(t, body):
                return True
            after = _skip(t, _statement(t, body))
            return _word(t, after) == "else" and _risky(t, after + 4)
    return False


def find_unbraced_if_constexpr_lines(text: str) -> list[int]:
    """Return sorted 1-based line numbers of unbraced risky `if constexpr` / `else` bodies."""
    t = _blank(text)
    lines: list[int] = []
    for m in _IF_CONSTEXPR_RE.finditer(t):
        body = _head(t, m.start())
        if body >= len(t):
            continue
        if _risky(t, body):
            lines.append(t.count("\n", 0, _skip(t, body)) + 1)
        after = _skip(t, _statement(t, body))
        if _word(t, after) == "else" and _risky(t, after + 4):
            lines.append(t.count("\n", 0, _skip(t, after + 4)) + 1)
    return sorted(set(lines))


def scan_if_constexpr_defects(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Scan CUDA/C++ files for `NVCC-01_UNBRACED_IF_CONSTEXPR_LOOP`."""
    for f in files:
        if f.suffix not in (".cu", ".cuh") or not f.is_file():
            continue
        raw = f.read_bytes().decode("utf-8", errors="replace")
        if "constexpr" not in raw:
            continue
        hit_lines = find_unbraced_if_constexpr_lines(raw)
        if not hit_lines:
            continue
        raw_lines = raw.splitlines()
        for ln in hit_lines:
            lo = max(0, ln - 3)
            hi = min(len(raw_lines), ln + 1)
            if any(_IF_CONSTEXPR_OK_RE.search(line) for line in raw_lines[lo:hi]):
                continue
            counts["unroll_hazards"] = counts.get("unroll_hazards", 0) + 1
            snippet_ln = raw_lines[ln - 1].strip()[:80] if 0 < ln <= len(raw_lines) else ""
            violations.append({
                "rule": "NVCC-01_UNBRACED_IF_CONSTEXPR_LOOP",
                "severity": "HIGH",
                "file": str(f),
                "line": ln,
                "snippet": (
                    f"Unbraced loop/switch body under `if constexpr` / `else` (`{snippet_ln}`) -> "
                    "NVCC 12.8..13.5 silently deletes a following `#pragma unroll` loop when the branch is discarded "
                    "(and NVCC 12.2..12.3 deletes any following statement); wrap the `if constexpr` / `else` body in `{ ... }` "
                    "(or `// NVCC_IF_CONSTEXPR_OK(reason=...)`)"
                ),
            })

"""Locale-safe numeric, dimension, kernel-name, and JSON report helpers."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parent.parent.parent

# ---------------------------------------------------------------------------
# Numeric & CSV parsing helpers (locale-safe for ru_RU / de_DE / en_US)
# ---------------------------------------------------------------------------

_SPACE_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:[ \xa0\u202f]\d{3})+(?:[.,]\d+)?(?:[eE][+-]?\d+)?$")
_DE_MIXED_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+,\d+(?:[eE][+-]?\d+)?$")
_EN_MIXED_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+\.\d+(?:[eE][+-]?\d+)?$")
_SINGLE_COMMA_RE = re.compile(r"^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$")
_MULTI_COMMA_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+$")
_MULTI_DOT_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_GROUPED_INT_ANY_RE = re.compile(r"^\d{1,3}(?:[ \xa0\u202f,.]\d{3})+$")


def parse_locale_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        fv = float(raw)
        return fv if math.isfinite(fv) else None
    s = str(raw).strip()
    if not s or "_" in s or s.lower() in ("n/a", "nan", "none", "-", "inf", "+inf", "-inf", "infinity", "-infinity"):
        return None
    had_space_sep = any(c in s for c in (" ", "\xa0", "\u202f"))
    if had_space_sep:
        if not _SPACE_THOUSANDS_RE.fullmatch(s):
            return None
        s = s.replace("\u202f", "").replace("\xa0", "").replace(" ", "").replace(",", ".")
    elif "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            if not _DE_MIXED_RE.fullmatch(s):
                return None
            s = s.replace(".", "").replace(",", ".")
        else:
            if not _EN_MIXED_RE.fullmatch(s):
                return None
            s = s.replace(",", "")
    elif "," in s:
        if s.count(",") == 1:
            if not _SINGLE_COMMA_RE.fullmatch(s):
                return None
            int_p, frac_p = s.split(",", 1)
            int_u = int_p.lstrip("+-")
            # en_US thousands (`1,000`, `12,345`, `123,456`): 1..3 non-zero leading digits + exact 3-digit fractional group.
            # Otherwise (`1234,567`, `0,125`, `0,000`, `1,2e5`, `50,73`), comma is a decimal separator.
            if 1 <= len(int_u) <= 3 and int_u != "0" and len(frac_p) == 3 and frac_p.isdigit():
                s = int_p + frac_p
            else:
                s = int_p + "." + frac_p
        else:
            if not _MULTI_COMMA_RE.fullmatch(s):
                return None
            s = s.replace(",", "")
    elif s.count(".") >= 2:
        if not _MULTI_DOT_RE.fullmatch(s):
            return None
        s = s.replace(".", "")
    elif not _PLAIN_NUM_RE.fullmatch(s):
        return None
    try:
        fv = float(s)
        return fv if math.isfinite(fv) else None
    except ValueError:
        return None


def _extract_dim_ints(raw: str) -> list[int]:
    s = str(raw or "").strip()
    if not s:
        return []
    if len(s) >= 2 and ((s[0] == "(" and s[-1] == ")") or (s[0] == "[" and s[-1] == "]")):
        s = s[1:-1].strip()
    if not s:
        return []
    # Case 1: comma-space tuple `(1 024, 1, 1)`, `(1,024, 1, 1)`, `(1.024, 1, 1)`, `(1\u202f024, 4, 2)`
    if re.search(r",\s+", s):
        out: list[int] = []
        for part in re.split(r",\s+", s):
            p = part.strip()
            if _GROUPED_INT_ANY_RE.fullmatch(p):
                out.append(int(re.sub(r"[ \xa0\u202f,.]", "", p)))
            else:
                out.extend(int(x) for x in re.findall(r"\d+", p))
        return out
    # Case 2: unspaced comma — single grouped int `1,024` vs compact tuple `(1,128,1)` / `4,256,1`
    if "," in s:
        if _MULTI_COMMA_RE.fullmatch(s) and not s.startswith(("+", "-")):
            return [int(s.replace(",", ""))]
        out = []
        for part in s.split(","):
            p = part.strip()
            if _GROUPED_INT_ANY_RE.fullmatch(p):
                out.append(int(re.sub(r"[ \xa0\u202f,.]", "", p)))
            else:
                out.extend(int(x) for x in re.findall(r"\d+", p))
        return out
    # Case 3: space-delimited tuple (`128 1 1`, `1 128 1`, `1 256 128`) or NBSP/dot grouped single int
    s = re.sub(r"(?<=\d)[\u00a0\u202f]+(?=\d{3}(?!\d))", "", s)
    if _MULTI_DOT_RE.fullmatch(s) or re.fullmatch(r"\d{1,3}\.\d{3}", s):
        return [int(s.replace(".", ""))]
    return [int(x) for x in re.findall(r"\d+", s)]


def parse_dim_tuple(raw: str) -> int:
    nums = _extract_dim_ints(raw)
    if not nums:
        return 0
    prod = 1
    for n in nums:
        prod *= n
    return prod


def _parse_dim_xyz(raw: str) -> tuple[int, int, int]:
    nums = _extract_dim_ints(raw)
    if not nums:
        return (0, 0, 0)
    gx = nums[0]
    gy = nums[1] if len(nums) >= 2 else 1
    gz = nums[2] if len(nums) >= 3 else 1
    return (gx, gy, gz)


def _bytes_to_raw(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in ("kbyte", "kb", "kbytes"):
        return val * 1e3
    if u in ("kib", "kibyte"):
        return val * 1024.0
    if u in ("mbyte", "mb", "mbytes"):
        return val * 1e6
    if u in ("mib", "mibyte"):
        return val * (1024.0 ** 2)
    if u in ("gbyte", "gb", "gbytes"):
        return val * 1e9
    if u in ("gib", "gibyte"):
        return val * (1024.0 ** 3)
    return val


def short_kernel_name(demangled: str) -> str:
    s = demangled.strip()
    # NCU's demangler occasionally collapses `<<unnamed>::` into `<unnamed>::`,
    # unbalancing `<` vs `>` and truncating `short_name` to the last template arg (`2>`).
    if "<unnamed>::" in s and s.count("<") < s.count(">"):
        s = re.sub(r"(?<!<)<unnamed>::", "<<unnamed>::", s)
    # Protect `(anonymous namespace)` before scanning for the function parameter list `(` at template depth 0.
    s_norm = s.replace("(anonymous namespace)", "__anon_ns__")
    depth = 0
    param_paren = -1
    for idx, ch in enumerate(s_norm):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif ch == "(" and depth == 0:
            param_paren = idx
            break
    head = s_norm[:param_paren].strip() if param_paren != -1 else s_norm
    head = re.sub(r"^(?:void|int|float|__global__|static)\s+", "", head).strip()
    # Extract last space-delimited token outside <>
    depth = 0
    last_space = -1
    for idx, ch in enumerate(head):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif ch == " " and depth == 0:
            last_space = idx
    res = head[last_space + 1 :] if last_space != -1 else head
    return res.replace("__anon_ns__", "(anonymous namespace)")


def normalize_kernel_sig(
    name: str,
    *,
    strip_ns: str = "none",
    strip_inner_ns: bool = False,
    bool_to_num: bool = False,
) -> str:
    """Canonicalize a demangled kernel short/signature name across NSYS/NCU/cuobjdump format quirks.

    `strip_ns`:
      - `"none"` (default): preserves full outer namespaces (`r1_turing::k_gemm<64,true>`).
      - `"outer"`: strips only leading outer namespace(s) when `>= 2` segments (`ns::k` -> `k`, `a::b::k` -> `b::k`).
      - `"all"`: strips all namespace prefixes outside `<...>` (`a::b::k<64>` -> `k<64>`).
    `strip_inner_ns`: when True, also strips namespaces inside template `<...>` args (for unambiguous fallback).
    `bool_to_num`: when True, normalizes `true`/`false` to `1`/`0` (for unambiguous numeric-bool fallback).
    """
    s = short_kernel_name(str(name or ""))
    if not s:
        return ""
    s = re.sub(r"\(\s*bool\s*\)\s*1\b", "true", s)
    s = re.sub(r"\(\s*bool\s*\)\s*0\b", "false", s)
    s = re.sub(r"\(\s*(?:unsigned\s+|signed\s+)?(?:char|short|int|long(?:\s+long)?|size_t|uint\d+_t|int\d+_t)\s*\)\s*", "", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    if bool_to_num:
        s = re.sub(r"\btrue\b", "1", s)
        s = re.sub(r"\bfalse\b", "0", s)
    s = re.sub(r"\s+", "", s)
    t_idx = s.find("<")
    head = s if t_idx == -1 else s[:t_idx]
    tail = "" if t_idx == -1 else s[t_idx:]
    if strip_ns != "none" and "::" in head:
        if strip_ns == "all":
            head = head.rsplit("::", 1)[-1]
        elif strip_ns == "outer":
            head = head.split("::", 1)[-1]
    if strip_inner_ns and tail:
        tail = re.sub(r"(?:[A-Za-z_][A-Za-z0-9_]*::)+", "", tail)
    return head + tail


def build_kernel_lookup(entries: list[Any], name_fn: Any) -> dict[str, Any]:
    """Build namespace-safe hierarchical lookup (full-ns primary + unambiguous outer/all-stripped fallbacks)."""
    by_full: dict[str, list[Any]] = {}
    by_num: dict[str, list[Any]] = {}
    by_outer: dict[str, list[Any]] = {}
    by_bare: dict[str, list[Any]] = {}
    by_relaxed: dict[str, list[Any]] = {}
    for item in entries:
        nm = str(name_fn(item) or "")
        k_full = normalize_kernel_sig(nm, strip_ns="none")
        if not k_full:
            continue
        by_full.setdefault(k_full, []).append(item)
        k_num = normalize_kernel_sig(nm, strip_ns="none", bool_to_num=True)
        by_num.setdefault(k_num, []).append(item)
        k_outer = normalize_kernel_sig(nm, strip_ns="outer")
        if k_outer != k_full:
            by_outer.setdefault(k_outer, []).append(item)
        k_bare = normalize_kernel_sig(nm, strip_ns="all")
        if k_bare != k_full:
            by_bare.setdefault(k_bare, []).append(item)
        k_rel = normalize_kernel_sig(nm, strip_ns="all", strip_inner_ns=True, bool_to_num=True)
        by_relaxed.setdefault(k_rel, []).append(item)
    return {"full": by_full, "num": by_num, "outer": by_outer, "bare": by_bare, "relaxed": by_relaxed}


def _ns_heads_compatible(q_full: str, cand_full: str) -> bool:
    q_head = q_full.split("<", 1)[0]
    c_head = cand_full.split("<", 1)[0]
    return (
        "::" not in q_head
        or "::" not in c_head
        or q_head == c_head
        or q_head.endswith("::" + c_head)
        or c_head.endswith("::" + q_head)
    )


def match_kernel_lookup(name: str, lookup: dict[str, Any]) -> Any | None:
    """Resolve `name` via exact full-ns match, else unambiguous outer/inner-ns/bool fallback (never collides across namespaces)."""
    raw_compact = str(name or "").replace(" ", "")
    has_bare_01 = bool(re.search(r"(?<=[<,])[01](?=[,>])", raw_compact))
    k_full = normalize_kernel_sig(name, strip_ns="none")
    if not k_full:
        return None
    if has_bare_01:
        num_hits = lookup.get("num", {}).get(normalize_kernel_sig(name, strip_ns="none", bool_to_num=True), [])
        if len(num_hits) > 1:
            return None
    hits = lookup["full"].get(k_full)
    if hits:
        return hits[0]
    num_hits = lookup.get("num", {}).get(normalize_kernel_sig(name, strip_ns="none", bool_to_num=True), [])
    if len(num_hits) == 1:
        return num_hits[0]
    for tier_key, cand_k in (
        ("outer", normalize_kernel_sig(name, strip_ns="outer")),
        ("bare", normalize_kernel_sig(name, strip_ns="all")),
        ("relaxed", normalize_kernel_sig(name, strip_ns="all", strip_inner_ns=True, bool_to_num=True)),
    ):
        hits_t = lookup.get(tier_key, {}).get(cand_k) or lookup["full"].get(cand_k)
        if hits_t and len(hits_t) == 1:
            cand_full = next((fk for fk, vals in lookup["full"].items() if vals and vals[0] is hits_t[0]), "")
            if not cand_full or _ns_heads_compatible(k_full, cand_full):
                return hits_t[0]
    return None


def sha256_canonical(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _load_json_report(path: Path, expected_kinds: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Load a gpu_diag JSON file with clear errors if a binary trace or wrong file is passed."""
    if not path.exists():
        raise RuntimeError(f"JSON report not found: `{path}`")
    if path.suffix in (".nsys-rep", ".sqlite"):
        raise RuntimeError(f"`{path}` is a raw Nsight Systems trace, not a JSON report. Run `gpu_diag.py nsys {path} --out /tmp/diag_nsys.json` first.")
    if path.suffix in (".ncu-rep", ".ncu-repz"):
        raise RuntimeError(f"`{path}` is a raw Nsight Compute report, not a JSON report. Run `gpu_diag.py ncu {path} --out /tmp/diag_ncu.json` first.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to parse JSON report `{path}`: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object in `{path}`, got {type(data).__name__}")
    if expected_kinds:
        kind = data.get("kind")
        if not kind and "findings" in data and "manifest_sha256" in data:
            kind = "manifest"
        _xe_equiv = {"nsys": "xe_trace", "ncu": "xe_hotspots", "audit": "xe_audit"}
        _allowed = set(expected_kinds) | {_xe_equiv[k] for k in expected_kinds if k in _xe_equiv}
        if kind not in _allowed:
            raise RuntimeError(f"`{path}` has kind={kind!r}; expected one of {expected_kinds}.")
    return data


def _extract_json_array_from_cli_stdout(stdout: str) -> list[Any] | None:
    """Extract the top-level JSON array emitted by `nsys analyze --format json` (ignoring `[path]` log prefixes)."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"(?m)^\[", stdout):
        try:
            obj, _ = dec.raw_decode(stdout, m.start())
            if isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            continue
    return None




def _compact_kname(name: str, max_len: int = 64) -> str:
    """Shorten verbose C++ templated kernel names for compact terminal tables (JSON keeps full name)."""
    s = re.sub(r"^\s*(?:void|__global__)\s+", "", str(name or "")).strip()
    s = re.sub(r"(?:[A-Za-z_][A-Za-z0-9_]*::)+", "", s)
    s = s.replace("(bool)1", "1").replace("(bool)0", "0")
    s = re.sub(r"\((?:unsigned\s+)?(?:char|short|int|long(?:\s+long)?)\)", "", s)
    s = re.sub(r",\s+", ",", s)
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s

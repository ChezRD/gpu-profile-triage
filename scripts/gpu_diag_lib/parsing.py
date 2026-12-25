"""Locale-safe numeric, dimension, kernel-name, and JSON report helpers."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parent.parent.parent

# ---------------------------------------------------------------------------
# Numeric & CSV parsing helpers (locale-safe for ru_RU / de_DE / en_US)
# ---------------------------------------------------------------------------

def parse_locale_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if not s or s.lower() in ("n/a", "nan", "none", "-"):
        return None
    # Strip thousands separators (regular space, NBSP, narrow NBSP \u202f)
    s = s.replace("\u202f", "").replace("\xa0", "").replace(" ", "")
    # Handle comma vs dot decimal separators:
    # - "1,234.56" -> comma is thousands sep
    # - "50,73" -> comma is decimal sep
    # - "1,234,567" -> commas are thousands sep
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) != 3:
            s = s.replace(",", ".")
        elif len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3:
            # Ambiguous e.g. "0,000" (ru_RU decimal) vs "1,000" (en_US thousands)
            # In Nsight Russian locale, thousands use space, decimal uses comma.
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse_dim_tuple(raw: str) -> int:
    nums = [int(x) for x in re.findall(r"\d+", str(raw or ""))]
    if not nums:
        return 0
    prod = 1
    for n in nums:
        prod *= n
    return prod


def _parse_dim_xyz(raw: str) -> tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", str(raw or ""))]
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
    # Find the parameter-list '(' at template angle-bracket depth 0 (avoids cutting `(EpMode)1` inside `<...>`)
    depth = 0
    param_paren = -1
    for idx, ch in enumerate(s):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif ch == "(" and depth == 0:
            param_paren = idx
            break
    head = s[:param_paren].strip() if param_paren != -1 else s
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
    return head[last_space + 1 :] if last_space != -1 else head


def sha256_canonical(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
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
        if kind not in expected_kinds:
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

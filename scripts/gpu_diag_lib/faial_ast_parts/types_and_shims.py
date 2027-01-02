"""Faial regexes, element byte-width map, warp shims, and template wrappers."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

_FAIAL_QF_BV_NOTE_RE = re.compile(
    r"WARNING:\s*(?:arithmetic solver cannot handle[^\n\"]*falling back to bit-vector arithmetic[^\n\"]*"
    r"|user set bit-vector logic[^\n\"]*)",
    re.IGNORECASE,
)
_FAIAL_WARN_RE = re.compile(
    r"WARNING:\s*(?:UA:|BC:|asm:\s*dropping|arithmetic solver|cannot|could not|ignoring|unsupported)[^\n\"]*"
    r"|Unsupported loop range[^\n\"]*"
    r"|Not_implemented\([^\n\"]*"
    r"|D_lang\.lower_switch[^\n\"]*",
    re.IGNORECASE,
)
_FAIAL_FATAL_RE = re.compile(
    r"ToolError[^\n]*|Parse error[^\n]*|fatal error:[^\n]*|cu-to-json[^\n]*(?:failed|error)[^\n]*"
    r"|is unsupported:[^\n]*|ERROR:\s*No kernels found[^\n]*|internal error,\s*uncaught exception(?::\s*\n\s*[^\n]+)?"
    r"|Failure\(\"Internal error:[^\n]*|Fatal error:[^\n]*|unknown option[^\n]*|kernel '[^']+' not found[^\n]*"
    r"|(?:^|\n)\s*(?:ERROR|Error|FATAL|faial)[^\n]*(?:\bDATA RACE\b|\bdata-race\b|\btimed?\s*out\b)[^\n]*"
    r"|Kernel\s+'[^']+'\s+has\s+data-race[^\n]*|\bDATA RACE\b\s*[:!][^\n]*|\bZ3\s+timed?\s*out\b[^\n]*",
    re.IGNORECASE,
)
_FAIAL_COST_UNDEF_VAR_RE = re.compile(
    r"could not simulate cost\b.*?undefined variable:\s*(@?[A-Za-z_][A-Za-z0-9_.]*)",
    re.IGNORECASE,
)
_FAIAL_COST_UNKNOWN_READ_RE = re.compile(
    r"could not simulate cost\b.*?unknown read:\s*([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)
_FAIAL_COST_UNKNOWN_CALL_RE = re.compile(
    r"could not simulate cost\b.*?unknown function call:\s*([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)

_TYPE_ELEM_BYTES_MAP: dict[str, int] = {
    # 16-byte vector types (4 banks/thread; quarter-warp 8-thread wavefronts on SMEM LDS.128)
    "uint4": 16, "int4": 16, "float4": 16, "double2": 16, "longlong2": 16, "ulonglong2": 16,
    "__int128": 16, "unsigned __int128": 16, "__int128_t": 16, "__uint128_t": 16,
    # 8-byte vector / 64-bit scalar types (2 banks/thread; half-warp 16-thread wavefronts on SMEM LDS.64)
    "uint2": 8, "int2": 8, "float2": 8, "double": 8, "long long": 8, "unsigned long long": 8,
    "int64_t": 8, "uint64_t": 8, "size_t": 8, "ptrdiff_t": 8, "long": 8, "unsigned long": 8,
    "short4": 8, "ushort4": 8,
    # 4-byte scalar / packed types
    "int": 4, "unsigned int": 4, "signed int": 4, "int32_t": 4, "uint32_t": 4, "float": 4,
    "half2": 4, "__half2": 4, "__nv_bfloat162": 4, "__bfloat162": 4, "nv_bfloat162": 4,
    "char4": 4, "uchar4": 4, "short2": 4, "ushort2": 4,
    "__nv_fp8x4_e4m3": 4, "__nv_fp8x4_e5m2": 4, "__nv_fp8x4_storage_t": 4,
    # 2-byte scalar / packed types
    "short": 2, "unsigned short": 2, "signed short": 2, "int16_t": 2, "uint16_t": 2,
    "half": 2, "__half": 2, "__nv_bfloat16": 2, "__bfloat16": 2, "nv_bfloat16": 2,
    "char2": 2, "uchar2": 2, "__nv_fp8x2_e4m3": 2, "__nv_fp8x2_e5m2": 2, "__nv_fp8x2_storage_t": 2,
    # 1-byte scalar types
    "char": 1, "signed char": 1, "unsigned char": 1, "int8_t": 1, "uint8_t": 1, "bool": 1,
    "__nv_fp8_e4m3": 1, "__nv_fp8_e5m2": 1, "__nv_fp8_storage_t": 1,
}


def _parse_block_dim_threads(bdim: str) -> int | None:
    """Return total threads per CTA from a faial `-b` spec (`128`, `[32,4]`, `32,4,1`), or None if unparseable."""
    nums = [int(x) for x in re.findall(r"\d+", str(bdim or ""))]
    if not nums or any(n <= 0 for n in nums):
        return None
    prod = 1
    for n in nums:
        prod *= n
    return prod


_LAUNCH_BOUNDS_RE = re.compile(r"\b__launch_bounds__\s*\(\s*(\d+)\b")


def _type_elem_bytes(t_obj: Any) -> int | None:
    """Return element byte width for a Clang AST type object/qualType, stripping qualifiers, pointers, and array extents."""
    raw = str(t_obj.get("qualType") or t_obj.get("name") or "") if isinstance(t_obj, dict) else str(t_obj or "")
    if not raw:
        return None
    s = re.sub(r"\[[^\]]*\]", " ", raw)
    s = re.sub(r"\b(?:const|volatile|__restrict__|__restrict|restrict|struct|class|typename)\b", " ", s)
    s = s.replace("*", " ").replace("&", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if s in _TYPE_ELEM_BYTES_MAP:
        return _TYPE_ELEM_BYTES_MAP[s]
    tail = s.split("::")[-1].strip()
    return _TYPE_ELEM_BYTES_MAP.get(tail)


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
        if re.search(r"error|exception|fatal|fail|invalid|unsupported|syntax|parse|not found|undeclared", ln, re.IGNORECASE)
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


_INT_OR_BOOL_TYPE_RE = re.compile(
    r"\b(?:int|bool|long|short|char|size_t|ptrdiff_t|intptr_t|uintptr_t|u?int(?:8|16|32|64)_t|unsigned|signed)\b"
)


def _is_int_or_bool_type(t_obj: Any) -> bool:
    qn = str(t_obj.get("qualType") or t_obj.get("name") or "") if isinstance(t_obj, dict) else str(t_obj or "")
    qn = re.sub(r"\b(?:const|constexpr|volatile)\b", " ", qn).strip()
    if any(bad in qn for bad in ("float", "double", "half", "*", "[", "&", "struct", "class")):
        return False
    return bool(_INT_OR_BOOL_TYPE_RE.search(qn))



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
        if s.startswith(("template ", "namespace ")):
            lines.append(s if s.endswith((";", "}")) else f"{s};")
        else:
            lines.append(f"template __global__ void {s};")
    h = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:10]
    wrap = work_dir / f"faial_wrap_{h}.cu"
    wrap.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wrap



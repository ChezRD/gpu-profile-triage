"""Authoritative SM/rung capabilities parsed directly from NVIDIA CUDA `.h` headers + live `libcuda.so.1`."""
from __future__ import annotations

import ctypes
import functools
import os
import re
import shutil
from pathlib import Path
from typing import Any

# Fallback solely for fields NVIDIA's headers delegate to runtime `cudaDeviceProp` when no GPU of that CC is attached.
_OFFLINE_MAX_WARPS_PER_SM: dict[tuple[int, int], int] = {
    (7, 5): 32,
    (8, 6): 48,
    (8, 7): 48,
    (8, 8): 48,
    (8, 9): 48,
    (12, 0): 48,
    (12, 1): 48,
}
_DEFAULT_MAX_WARPS_PER_SM = 64
_DEFAULT_MAX_REGS_PER_SM = 65536
_PRE_VOLTA_SMEM_PER_SM: dict[int, tuple[int, int]] = {
    5: (65536, 49152),
    6: (98304, 49152),
}

_SM_RE = re.compile(r"^(?:sm_)?(\d+)([af])?$", re.IGNORECASE)
_CASE_RE = re.compile(r"\bcase\s+(\d+)\s*:")
_DEFAULT_RE = re.compile(r"\bdefault\s*:")
_VALUE_RE = re.compile(r"\bvalue\s*=\s*([^;]+);")
_SHMEM_LE_RE = re.compile(r"\*\s*shMemSize\s*=\s*(\d+)\s*\*\s*1024\s*;")
_ARCH_GE_RE = re.compile(r"__CUDA_ARCH__\s*>=\s*(\d+)")
_ENUM_RE = re.compile(r"\b(CU_DEVICE_ATTRIBUTE_[A-Z0-9_]+)\s*=\s*(\d+)")


def find_cuda_include_dir() -> Path | None:
    """Locate installed NVIDIA CUDA toolkit `include/` directory (containing `cuda_occupancy.h`)."""
    candidates: list[Path] = []
    for env_k in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"):
        val = os.environ.get(env_k)
        if val:
            candidates.append(Path(val) / "include")
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.append(Path(nvcc).resolve().parent.parent / "include")
    from .file_routing import host_paths_cfg
    candidates.extend(Path(str(d)) for d in (host_paths_cfg().get("cuda_include_dirs") or ()))
    seen: set[Path] = set()
    for c in candidates:
        rc = c.resolve() if c.exists() else c
        if rc in seen:
            continue
        seen.add(rc)
        if (rc / "cuda_occupancy.h").is_file():
            return rc
    return None


_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)


def _strip_comments(text: str) -> str:
    return _COMMENT_RE.sub("", text)


def _find_matching_brace(text: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _extract_c_function_body(text: str, fn_name: str) -> str:
    m = re.search(rf"\b{re.escape(fn_name)}\s*\([^)]*\)\s*\{{", text)
    if not m:
        raise ValueError(f"Function `{fn_name}` not found in cuda_occupancy.h")
    start = m.end() - 1
    end = _find_matching_brace(text, start)
    if end < 0:
        raise ValueError(f"Unbalanced braces while parsing `{fn_name}` in cuda_occupancy.h")
    return text[start + 1 : end]


def _extract_switch_cases(body: str) -> tuple[dict[int, str], str | None]:
    """Parse top-level `switch (...) { case N: ... }` arms from a comment-stripped C function body."""
    m = re.search(r"\bswitch\s*\([^)]*\)\s*\{", body)
    if not m:
        return {}, None
    start = m.end() - 1
    end = _find_matching_brace(body, start)
    if end < 0:
        return {}, None
    sw = body[start + 1 : end]
    labels: list[tuple[int, int, str]] = []
    cur_depth = 0
    pos = 0
    while pos < len(sw):
        ch = sw[pos]
        if ch == "{":
            cur_depth += 1
            pos += 1
        elif ch == "}":
            cur_depth -= 1
            pos += 1
        elif cur_depth == 0:
            mc = _CASE_RE.match(sw, pos)
            if mc:
                labels.append((mc.start(), mc.end(), mc.group(1)))
                pos = mc.end()
                continue
            md = _DEFAULT_RE.match(sw, pos)
            if md:
                labels.append((md.start(), md.end(), "default"))
                pos = md.end()
                continue
            pos += 1
        else:
            pos += 1

    pending: list[str] = []
    cases: dict[int, str] = {}
    default_body: str | None = None
    for idx, (_ls, le, lbl) in enumerate(labels):
        next_start = labels[idx + 1][0] if (idx + 1 < len(labels)) else len(sw)
        seg = sw[le:next_start].strip()
        pending.append(lbl)
        if not seg:
            continue
        if seg.startswith("{"):
            b_end = _find_matching_brace(seg, 0)
            if b_end > 0:
                seg = seg[1:b_end].strip()
        for pl in pending:
            if pl == "default":
                default_body = seg
            else:
                cases[int(pl)] = seg
        pending.clear()
    return cases, default_body


def _eval_minor_if_chain(arm: str, minor: int) -> str | None:
    """Resolve top-level `if (cond) { ... } else if (...) { ... } else { ... }` using balanced braces."""
    pos = 0
    matched_any = False
    while pos < len(arm):
        m_if = re.search(r"\b(?:else\s+)?if\s*\(", arm[pos:])
        if not m_if:
            break
        if_start = pos + m_if.start()
        prefix = arm[pos:if_start].strip()
        if prefix and matched_any:
            break
        p_open = pos + m_if.end() - 1
        p_depth = 0
        p_close = -1
        for i in range(p_open, len(arm)):
            if arm[i] == "(":
                p_depth += 1
            elif arm[i] == ")":
                p_depth -= 1
                if p_depth == 0:
                    p_close = i
                    break
        if p_close < 0:
            break
        cond = arm[p_open + 1 : p_close]
        # Skip only when condition references computeMinor or isTuring (not size == 0 ladder!)
        if "computeMinor" not in cond and "isTuring" not in cond:
            break
        b_open = arm.find("{", p_close + 1)
        if b_open < 0:
            break
        b_close = _find_matching_brace(arm, b_open)
        if b_close < 0:
            break
        matched_any = True
        cond_true = False
        if "isTuring" in cond:
            is_turing = minor == 5
            cond_true = (not is_turing) if "!" in cond else is_turing
        else:
            eq_nums = [int(x) for x in re.findall(r"computeMinor\s*==\s*(\d+)", cond)]
            cond_true = minor in eq_nums
        if cond_true:
            return arm[b_open + 1 : b_close].strip()
        pos = b_close + 1
        m_else = re.match(r"\s*else\s*\{", arm[pos:])
        if m_else:
            eb_open = pos + m_else.end() - 1
            eb_close = _find_matching_brace(arm, eb_open)
            if eb_close > 0:
                return arm[eb_open + 1 : eb_close].strip()
    return None


def _eval_value_arm(arm: str, minor: int, *, cta_limit_blocks: int = 0) -> int | None:
    """Evaluate NVIDIA `cuda_occupancy.h` case arm to an integer."""
    sub_cases, sub_def = _extract_switch_cases(arm)
    if sub_cases or sub_def is not None:
        sub_arm = sub_cases.get(minor, sub_def)
        if sub_arm is not None:
            return _eval_value_arm(sub_arm, minor, cta_limit_blocks=cta_limit_blocks)
    branch = _eval_minor_if_chain(arm, minor)
    target = branch if branch is not None else arm
    m_bar = re.search(r"\bnumBarriersAvailable\s*=\s*([^;]+);", target)
    if m_bar:
        return _eval_simple_expr(m_bar.group(1), minor, cta_limit_blocks)
    m_val = _VALUE_RE.search(target)
    if m_val:
        return _eval_simple_expr(m_val.group(1), minor, cta_limit_blocks)
    ms = _SHMEM_LE_RE.findall(target)
    if ms:
        return max(int(x) for x in ms) * 1024
    return None


def _eval_simple_expr(expr: str, minor: int, cta_limit_blocks: int) -> int:
    s = expr.strip()
    if s.isdigit():
        return int(s)
    if s == "ctaLimitBlocks":
        return cta_limit_blocks
    m_mul = re.match(r"^ctaLimitBlocks\s*\*\s*(\d+)$", s)
    if m_mul:
        return cta_limit_blocks * int(m_mul.group(1))
    m_turing = re.match(r"^\(isTuring\)\s*\?\s*(\d+)\s*:\s*(\d+)$", s)
    if m_turing:
        return int(m_turing.group(1)) if minor == 5 else int(m_turing.group(2))
    m_ter = re.match(r"^properties->computeMinor\s*\?\s*(\d+)\s*:\s*(\d+)$", s)
    if m_ter:
        return int(m_ter.group(1)) if minor else int(m_ter.group(2))
    raise ValueError(f"Unsupported expression in cuda_occupancy.h: `{expr}`")


@functools.lru_cache(maxsize=8)
def _load_parsed_occupancy_header(occ_path_str: str, _mtime_ns: int) -> dict[str, tuple[dict[int, str], str | None]]:
    text = _strip_comments(Path(occ_path_str).read_text(encoding="utf-8", errors="ignore"))
    out: dict[str, tuple[dict[int, str], str | None]] = {}
    for fn in (
        "cudaOccSMemAllocationGranularity",
        "cudaOccRegAllocationMaxPerThread",
        "cudaOccRegAllocationGranularity",
        "cudaOccSubPartitionsPerMultiprocessor",
        "cudaOccMaxBlocksPerMultiprocessor",
        "cudaOccAlignUpShmemSizeVoltaPlus",
        "cudaOccMaxBlocksPerSMBlockBarrierLimit",
        "cudaOccMaxVirtualResourceCountPerSM",
    ):
        out[fn] = _extract_switch_cases(_extract_c_function_body(text, fn))
    return out


@functools.lru_cache(maxsize=8)
def _load_feature_min_archs(inc_dir_str: str) -> dict[str, int]:
    """Read minimum `__CUDA_ARCH__` guards directly from NVIDIA feature headers."""
    inc = Path(inc_dir_str)
    guards: dict[str, int] = {}
    file_map = {
        "dp4a": ("sm_61_intrinsics.h", 610),
        "bf16": ("cuda_bf16.hpp", 800),
        "cp_async": ("cuda_pipeline_helpers.h", 800),
        "fp8": ("cuda_fp8.hpp", 890),
        "fp4": ("cuda_fp4.hpp", 1000),
    }
    for feat, (fname, default_min) in file_map.items():
        p = inc / fname
        if not p.is_file():
            guards[feat] = default_min
            continue
        vals = sorted({int(x) for x in _ARCH_GE_RE.findall(p.read_text(encoding="utf-8", errors="ignore"))})
        if feat == "bf16":
            guards[feat] = 800 if 800 in vals else (vals[-1] if vals else default_min)
        elif feat == "fp8":
            guards[feat] = 890 if 890 in vals else default_min
        elif feat == "cp_async":
            guards[feat] = 800 if 800 in vals else default_min
        elif feat == "fp4":
            guards[feat] = 1000 if 1000 in vals else default_min
        else:
            guards[feat] = vals[0] if vals else default_min
    return guards


def _parse_arch_major_minor(arch: str) -> tuple[int, int]:
    raw = (arch or "").strip().lower()
    m = _SM_RE.match(raw)
    if not m:
        raise ValueError(f"Unsupported/unknown SM architecture `{arch}`")
    num = int(m.group(1))
    return num // 10, num % 10


def get_sm_hw_caps_from_headers(arch: str) -> tuple[int, int, int, int, int, int, int, int] | None:
    """Resolve `(max_regs_sm, max_warps_sm, max_ctas_sm, max_smem_sm, rsv_smem, smem_align, max_bar_sm, max_smem_block)` from `cuda_occupancy.h`."""
    inc = find_cuda_include_dir()
    if inc is None:
        return None
    occ_p = inc / "cuda_occupancy.h"
    parsed = _load_parsed_occupancy_header(str(occ_p), occ_p.stat().st_mtime_ns)
    major, minor = _parse_arch_major_minor(arch)

    def _lookup(fn: str, *, cta_limit_blocks: int = 0) -> int | None:
        cases, default_b = parsed[fn]
        arm = cases.get(major, default_b)
        if arm is None:
            return None
        return _eval_value_arm(arm, minor, cta_limit_blocks=cta_limit_blocks)

    smem_align = _lookup("cudaOccSMemAllocationGranularity")
    max_ctas = _lookup("cudaOccMaxBlocksPerMultiprocessor")
    if smem_align is None or max_ctas is None:
        return None
    max_bar = _lookup("cudaOccMaxBlocksPerSMBlockBarrierLimit", cta_limit_blocks=max_ctas)
    if max_bar is None:
        max_bar = max_ctas * 2 if major < 8 else max_ctas
    if major >= 7:
        max_smem_sm = _lookup("cudaOccAlignUpShmemSizeVoltaPlus")
        if max_smem_sm is None:
            return None
        rsv_smem = 1024 if major >= 8 else 0
        max_smem_block = max_smem_sm - rsv_smem
    else:
        max_smem_sm, max_smem_block = _PRE_VOLTA_SMEM_PER_SM.get(major, (65536, 49152))
        rsv_smem = 0
    max_warps = _OFFLINE_MAX_WARPS_PER_SM.get((major, minor), _DEFAULT_MAX_WARPS_PER_SM)
    return (
        _DEFAULT_MAX_REGS_PER_SM,
        max_warps,
        max_ctas,
        max_smem_sm,
        rsv_smem,
        smem_align,
        max_bar,
        max_smem_block,
    )


def get_sm_feature_flags(arch: str) -> dict[str, Any]:
    """Derive architecture feature flags using `__CUDA_ARCH__` guards parsed from NVIDIA CUDA `.h` files."""
    major, minor = _parse_arch_major_minor(arch)
    cc_arch = major * 100 + minor * 10
    inc = find_cuda_include_dir()
    mins = _load_feature_min_archs(str(inc)) if inc is not None else {
        "dp4a": 610, "bf16": 800, "cp_async": 800, "fp8": 890, "fp4": 1000,
    }
    return {
        "source": f"cuda_headers:{inc}" if inc is not None else "builtin_fallback",
        "cc_arch": cc_arch,
        "has_dp4a": cc_arch >= mins["dp4a"],
        "has_bf16": cc_arch >= mins["bf16"],
        "has_cp_async": cc_arch >= mins["cp_async"],
        "has_fp8_header": cc_arch >= mins["fp8"],
        "has_fp4_header": cc_arch >= mins["fp4"],
        "has_imma_s8": cc_arch >= 750,
        "has_imma_s4": 750 <= cc_arch <= 890,
        "has_bmma_xor": 750 <= cc_arch <= 890,
        "has_bmma_and": 800 <= cc_arch <= 900,
    }


@functools.lru_cache(maxsize=4)
def _load_cuda_h_attr_enums(cuda_h_str: str, _mtime_ns: int) -> dict[str, int]:
    text = Path(cuda_h_str).read_text(encoding="utf-8", errors="ignore")
    return {m.group(1): int(m.group(2)) for m in _ENUM_RE.finditer(text)}


def probe_live_cuda_device(dev_idx: int = 0) -> dict[str, Any] | None:
    """Query live CUDA device properties via `libcuda.so.1` using exact enum IDs parsed from `cuda.h`."""
    inc = find_cuda_include_dir()
    if inc is None or not (inc / "cuda.h").is_file():
        return None
    cuda_h = inc / "cuda.h"
    enums = _load_cuda_h_attr_enums(str(cuda_h), cuda_h.stat().st_mtime_ns)
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    if lib.cuInit(0) != 0:
        return None
    dev = ctypes.c_int()
    if lib.cuDeviceGet(ctypes.byref(dev), dev_idx) != 0:
        return None

    def _get_attr(name: str) -> int | None:
        eid = enums.get(name)
        if eid is None:
            return None
        val = ctypes.c_int()
        rc = lib.cuDeviceGetAttribute(ctypes.byref(val), eid, dev.value)
        return int(val.value) if rc == 0 else None

    name_buf = ctypes.create_string_buffer(128)
    lib.cuDeviceGetName(name_buf, 128, dev.value)
    maj = _get_attr("CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR")
    min_v = _get_attr("CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR")
    warp_sz = _get_attr("CU_DEVICE_ATTRIBUTE_WARP_SIZE") or 32
    max_th_sm = _get_attr("CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR")
    l2_b = _get_attr("CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE")
    if maj is None or min_v is None:
        return None
    vram_bytes: int | None = None
    for mem_fn_name in ("cuDeviceTotalMem_v2", "cuDeviceTotalMem"):
        mem_fn = getattr(lib, mem_fn_name, None)
        if mem_fn is None:
            continue
        tot_b = ctypes.c_size_t(0)
        if mem_fn(ctypes.byref(tot_b), dev.value) == 0 and tot_b.value > 0:
            vram_bytes = int(tot_b.value)
            break
    return {
        "source": f"libcuda+cuda.h:{cuda_h}",
        "device_index": dev_idx,
        "name": name_buf.value.decode("utf-8", errors="replace"),
        "major": maj,
        "minor": min_v,
        "sm": f"sm_{maj}{min_v}{'a' if maj >= 9 else ''}",
        "sm_num": maj * 10 + min_v,
        "sm_count": _get_attr("CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT"),
        "l2_bytes": l2_b,
        "l2_mb": round(l2_b / (1024.0 * 1024.0), 3) if l2_b else None,
        "vram_bytes": vram_bytes,
        "vram_gb": round(vram_bytes / (1024.0 ** 3), 3) if vram_bytes else None,
        "warp_size": warp_sz,
        "max_warps_per_sm": (max_th_sm // warp_sz) if max_th_sm else None,
        "max_ctas_per_sm": _get_attr("CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR"),
        "max_regs_per_sm": _get_attr("CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR"),
        "max_smem_per_sm": _get_attr("CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR"),
        "max_smem_per_block": _get_attr("CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN"),
        "reserved_smem_bytes": _get_attr("CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK"),
    }


def resolve_sm_hw_caps_authoritative(
    arch: str,
    *,
    fallback_table: dict[str, tuple[int, int, int, int, int, int, int, int]] | None = None,
    prefer_live: bool = True,
) -> tuple[tuple[int, int, int, int, int, int, int, int], str]:
    """Return `(caps_tuple, source_label)` preferring live `libcuda+cuda.h`, then `cuda_occupancy.h`, then fallback."""
    major, minor = _parse_arch_major_minor(arch)
    target_num = major * 10 + minor
    hdr_caps = get_sm_hw_caps_from_headers(arch)
    if prefer_live:
        live = probe_live_cuda_device(0)
        if live is not None and live.get("sm_num") == target_num:
            base = hdr_caps or (fallback_table or {}).get(arch.lower())
            if base is not None:
                return (
                    (
                        live["max_regs_per_sm"] or base[0],
                        live["max_warps_per_sm"] or base[1],
                        live["max_ctas_per_sm"] or base[2],
                        live["max_smem_per_sm"] or base[3],
                        live["reserved_smem_bytes"] if live["reserved_smem_bytes"] is not None else base[4],
                        base[5],
                        base[6],
                        live["max_smem_per_block"] or base[7],
                    ),
                    str(live["source"]),
                )
    if hdr_caps is not None:
        return hdr_caps, f"cuda_occupancy.h:{find_cuda_include_dir()}"
    if fallback_table:
        key = (arch or "").strip().lower()
        for k in (key, key.rstrip("af"), f"{key.rstrip('af')}a"):
            if k in fallback_table:
                return fallback_table[k], "builtin_fallback"
    raise ValueError(f"Unsupported/unknown SM architecture `{arch}` (not found in cuda_occupancy.h or fallback).")

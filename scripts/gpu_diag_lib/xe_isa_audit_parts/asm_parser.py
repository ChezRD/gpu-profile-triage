"""Intel Xe IGC/ocloc/Mesa-ANV `.asm` and `.ze_info` parsers and ZEBin/ISA collectors."""
from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..common import run_cmd
from ..config_loader import load_xe_isa_gates_cfg
from ..xe_caps import (
    XE_DISASM_PROBE_ORDER,
    XE_FALLBACK_ARCH,
    XE_RUNG_PROFILES,
    is_xe_slm_pow2_cliff,
    xe_slm_allocated_bytes,
)

_XE_GATES_CFG = load_xe_isa_gates_cfg()
_XE_RUNGS_DEFAULT = XE_RUNG_PROFILES["all"]
_XE_ISA_RULES: dict[str, dict[str, Any]] = {
    str(k): dict(v) for k, v in (_XE_GATES_CFG.get("rules") or {}).items()
}
_XE_BIN_SEARCH_DIRS: tuple[str, ...] = tuple(
    str(p) for p in ((_XE_GATES_CFG.get("tools") or {}).get("bin_search_dirs") or ())
)
_XE_ZE_INFO_FIELDS: tuple[str, ...] = tuple(
    str(k) for k in ((_XE_GATES_CFG.get("tools") or {}).get("ze_info_fields") or ())
)
_XE_ZE_INFO_KV_RE = re.compile(r"^(" + "|".join(re.escape(k) for k in _XE_ZE_INFO_FIELDS) + r"):\s+(.+)$")
_XE_DPAS_INT_BITS: dict[str, int] = {
    str(k).lower(): int(v) for k, v in (_XE_GATES_CFG.get("dpas_int_bits") or {}).items()
}
_OCLOC_DISASM_ARCHS = XE_DISASM_PROBE_ORDER


def _find_bin(name: str) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    for d in _XE_BIN_SEARCH_DIRS:
        cand = Path(d) / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _parse_ze_info(ze_info_path: Path) -> dict[str, dict[str, Any]]:
    """Pure-stdlib parser for ocloc `.ze_info` YAML metadata (grf_count, simd_size, has_dpas, spill_mem_size, slm_size)."""
    if not ze_info_path.is_file():
        return {}
    meta: dict[str, dict[str, Any]] = {}
    cur_name: str | None = None
    in_kernels = False
    for raw in ze_info_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if s == "kernels:":
            in_kernels = True
            cur_name = None
            continue
        if in_kernels and re.match(r"^[a-zA-Z0-9_]+:$", raw):
            in_kernels = False
            cur_name = None
            continue
        if not in_kernels:
            continue
        m_name = re.match(r"^-\s+name:\s+(.+)$", s)
        if m_name and raw.startswith("  - "):
            cur_name = m_name.group(1).strip().strip("'\"")
            meta.setdefault(cur_name, {})
            continue
        if cur_name is None:
            continue
        m_kv = _XE_ZE_INFO_KV_RE.match(s)
        if m_kv:
            k, v = m_kv.group(1), m_kv.group(2).strip().lower()
            if v in ("true", "false"):
                meta[cur_name][k] = (v == "true")
            else:
                try:
                    meta[cur_name][k] = int(v)
                except ValueError:
                    meta[cur_name][k] = v
    return meta


def _normalize_kernel_name(stem: str) -> str:
    if stem.startswith(".text."):
        return stem[len(".text."):]
    return stem


_XE_PLATFORM_HEADER_MAP: dict[str, str] = {
    "DG2": "acm-g10",
    "ACM": "acm-g10",
    "MTL": "mtl-h",
    "ARL": "arl-h",
    "LNL": "lnl-m",
    "BMG": "bmg-g21",
    "PTL": "ptl-h",
    "PVC": "pvc",
}
_IGC_POST_EOT_FOOTER_RE = re.compile(
    r"^(?:L\d+:|(?:\(W\)\s+)?(?:nop\b|illegal\b|mov\s*\([^)]+\)\s+null<1>:ud\s+0x[0-9a-f]+:ud\b))",
    re.IGNORECASE,
)


def _resolve_asm_arch(txt: str, arch: str | None) -> str:
    if arch:
        return arch
    m_plat = re.search(r"^//\.platform\s+([A-Za-z0-9_-]+)", txt, re.MULTILINE)
    if m_plat:
        tag = m_plat.group(1).strip().upper()
        for prefix, mapped in _XE_PLATFORM_HEADER_MAP.items():
            if tag.startswith(prefix):
                return mapped
    return XE_FALLBACK_ARCH


def _parse_xe_asm_block(
    name: str,
    txt: str,
    source: str,
    ze_meta: dict[str, Any] | None = None,
    *,
    arch: str | None = None,
) -> dict[str, Any]:
    zm = ze_meta or {}
    resolved_arch = _resolve_asm_arch(txt, arch)
    m_kern = re.search(r"^//\.kernel\s+(\S+)", txt, re.MULTILINE)
    real_name = m_kern.group(1).strip() if m_kern else name
    display_name = f"{real_name} [{name}]" if (m_kern and real_name != name and "entry_" in name) else real_name

    lines = txt.splitlines()
    code_lines: list[str] = []
    lsc_lines: list[str] = []
    eot_indices: list[int] = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith(("//", "#", ";")):
            continue
        code_part = ln.split("//", 1)[0]
        code_stripped = code_part.strip()
        if not code_stripped or code_stripped.lower() == "illegal":
            continue
        code_lines.append(code_part)
        if re.search(r"\bsend[cs]?(?:\.[a-z0-9_]+)?\b", code_part, re.IGNORECASE):
            lsc_lines.append(ln)
        else:
            lsc_lines.append(code_part)
        if re.search(r"\bEOT\b|//\s*end of thread\b", ln, re.IGNORECASE):
            eot_indices.append(len(code_lines) - 1)
    if eot_indices:
        last_eot = eot_indices[-1]
        tail = code_lines[last_eot + 1 :]
        if tail and all(_IGC_POST_EOT_FOOTER_RE.match(t.strip()) for t in tail):
            code_lines = code_lines[: last_eot + 1]
            lsc_lines = lsc_lines[: last_eot + 1]
    code_txt = "\n".join(code_lines)
    lsc_txt = "\n".join(lsc_lines)

    xe1_spill_stores = len(re.findall(r"\bhword\s+scratch\s+(?:block\s+)?write\b", lsc_txt, re.IGNORECASE))
    xe1_spill_loads = len(re.findall(r"\bhword\s+scratch\s+(?:block\s+)?read\b", lsc_txt, re.IGNORECASE))
    # On Xe2/Xe3 (IGC 26.44+): Scratch Space Slot 1 (`ss[a0.1]`) = register spill/fill (`spill_size`),
    # whereas Scratch Space Slot 0 (`ss[a0.0]`) = per-thread private memory (`private_size`).
    xe2_spill_stores = len(re.findall(r"\bstore\.ugm\.[^\n]*\.ss\[a0\.1\]", lsc_txt, re.IGNORECASE))
    xe2_spill_loads = len(re.findall(r"\bload\.ugm\.[^\n]*\.ss\[a0\.1\]", lsc_txt, re.IGNORECASE))
    asm_private_ops = len(re.findall(r"\b(?:load|store)\.ugm\.[^\n]*\.ss\[a0\.0\]", lsc_txt, re.IGNORECASE))
    legacy_spills = len(
        re.findall(
            r"\bscratch_(?:read|write)\b|\bstack_(?:read|write)\b|\bsend\.(?:ugm|dc0)\b[^\n]*\bscratch\b|\b(?:load|store)\.ss\.",
            code_txt,
            re.IGNORECASE,
        )
    )
    asm_spill_stores = xe1_spill_stores + xe2_spill_stores
    asm_spill_loads = xe1_spill_loads + xe2_spill_loads
    asm_spill_ops = asm_spill_stores + asm_spill_loads + legacy_spills
    spills = asm_spill_ops
    spill_mem_bytes = int(zm.get("spill_size") or zm.get("spill_mem_size") or 0)
    private_mem_bytes = int(zm.get("private_size") or zm.get("private_mem_size") or 0)
    eu_thread_count = int(zm["eu_thread_count"]) if isinstance(zm.get("eu_thread_count"), int) else None
    if spill_mem_bytes > 0 and spills == 0:
        spills = max(1, (spill_mem_bytes + 31) // 32)

    m_mesa = re.search(r"SIMD(\d+) shader:\s*(\d+)\s*instructions.*?(\d+)\s*spills:\s*(\d+)\s*fills", txt, re.DOTALL)
    simd_m = m_mesa or re.search(r"SIMD(8|16|32)", txt, re.IGNORECASE)
    simd = int(zm["simd_size"]) if isinstance(zm.get("simd_size"), int) else (int(simd_m.group(1)) if simd_m else None)
    if simd is None:
        w32 = len(re.findall(r"\(32\|M0\)", code_txt))
        w16 = len(re.findall(r"\(16\|M(?:0|16)\)", code_txt))
        w8 = len(re.findall(r"\(8\|M0\)", code_txt))
        if w32 > 0 and w32 >= w16 and w32 >= w8:
            simd = 32
        elif w16 > 0 and w16 >= w8:
            simd = 16
        elif w8 > 0:
            simd = 8
    if m_mesa:
        spills = max(spills, int(m_mesa.group(3)))
    fills = int(m_mesa.group(4)) if m_mesa else asm_spill_loads
    insts = (
        int(m_mesa.group(2))
        if m_mesa
        else sum(1 for ln in code_lines if not re.match(r"^L\d+:$", ln.strip()))
    )
    grf_m = re.search(r"(?:numGRF|GRF|NumGRF|grf_count)\s*[:=]\s*(\d+)", txt, re.IGNORECASE)
    grf = int(zm["grf_count"]) if isinstance(zm.get("grf_count"), int) else (int(grf_m.group(1)) if grf_m else None)
    slm_bytes = int(zm.get("slm_size") or 0)

    dpas_lines = re.findall(r"^[^\n]*\bdpasw?\b[^\n]*$", code_txt, re.IGNORECASE | re.MULTILINE)
    dpas = len(dpas_lines)
    dpasw = sum(1 for ln in dpas_lines if re.search(r"\bdpasw\b", ln, re.IGNORECASE))
    dpas_low_rcount_ops = sum(1 for ln in dpas_lines if re.search(r"\bdpasw?\.8x[12]\b", ln, re.IGNORECASE))
    dpas_int8 = sum(1 for ln in dpas_lines if re.search(r":u?b\b", ln, re.IGNORECASE))
    dpas_int4 = sum(1 for ln in dpas_lines if re.search(r":[su]4\b", ln, re.IGNORECASE))
    dpas_int2 = sum(1 for ln in dpas_lines if re.search(r":[su]2\b", ln, re.IGNORECASE))
    dpas_fp16 = sum(1 for ln in dpas_lines if re.search(r":hf\b", ln, re.IGNORECASE))
    dpas_bf16 = sum(1 for ln in dpas_lines if re.search(r":bf\b", ln, re.IGNORECASE))
    dpas_tf32 = sum(1 for ln in dpas_lines if re.search(r":tf32\b", ln, re.IGNORECASE))
    dpas_fp8 = sum(1 for ln in dpas_lines if re.search(r":(?:bf8|hf8)\b", ln, re.IGNORECASE))
    dpas_fp4 = sum(1 for ln in dpas_lines if re.search(r":e2m1\b", ln, re.IGNORECASE))
    dpas_f16_acc = sum(1 for ln in dpas_lines if re.search(r"\bdpasw?\.\d+x\d+\s+\([^)]+\)\s+r\d+:hf\b", ln, re.IGNORECASE))
    dpas_bf16_acc = sum(1 for ln in dpas_lines if re.search(r"\bdpasw?\.\d+x\d+\s+\([^)]+\)\s+r\d+:bf\b", ln, re.IGNORECASE))
    _dummy_dpas_re = re.compile(
        r"\bdpasw?\.\d+x\d+\s+\([^)]+\)\s+r(\d+):[a-z0-9]+\s+null:[a-z0-9]+\s+r\1:[a-z0-9]+\s+r\1(?:\.0)?:[a-z0-9]+",
        re.IGNORECASE,
    )
    dpas_dummy_null_src_ops = sum(1 for ln in dpas_lines if _dummy_dpas_re.search(ln))
    _dpas_src_re = re.compile(
        r"\bdpasw?\.\d+x\d+\s+\([^)]+\)\s+\S+\s+\S+\s+\S+:([a-z0-9]+)\s+\S+:([a-z0-9]+)",
        re.IGNORECASE,
    )
    dpas_asymmetric_wide_a_ops = 0
    if simd == 8:
        for ln in dpas_lines:
            if _dummy_dpas_re.search(ln):
                continue
            m_src = _dpas_src_re.search(ln)
            if m_src:
                b_bits = _XE_DPAS_INT_BITS.get(m_src.group(1).lower(), 0)
                a_bits = _XE_DPAS_INT_BITS.get(m_src.group(2).lower(), 0)
                if a_bits > 0 and b_bits > 0 and a_bits > b_bits:
                    dpas_asymmetric_wide_a_ops += 1
    dpas_dtypes = [
        tag for tag, cnt in (
            ("fp16", dpas_fp16),
            ("bf16", dpas_bf16),
            ("tf32", dpas_tf32),
            ("fp8", dpas_fp8),
            ("fp4", dpas_fp4),
            ("int8", dpas_int8),
            ("int4", dpas_int4),
            ("int2", dpas_int2),
        )
        if cnt > 0
    ]

    dp4a = len(re.findall(r"\bdp4a\b", code_txt, re.IGNORECASE))
    fp64_ops = len(re.findall(r":df\b", code_txt))
    sends = len(re.findall(r"\bsend[cs]?(?:\.[a-z0-9_]+)?\b", code_txt, re.IGNORECASE))
    bars = max(
        len(re.findall(r"\bsync[\.\s]+bar\b|\bbarrier\b", code_txt, re.IGNORECASE)),
        int(zm.get("barrier_count") or 0),
    )
    byte_slm = len(re.findall(r"(?:send\.slm|load\.slm|store\.slm)[^\n]*\.(?:d8(?:u32|s32|u16|s16)?|b)\b", lsc_txt, re.IGNORECASE))
    slm_d16 = len(re.findall(r"(?:send\.slm|load\.slm|store\.slm)[^\n]*\.d16(?:u32|s32|u16|s16)?\b", lsc_txt, re.IGNORECASE))
    scalar_ugm_byte_d16_ops = len(re.findall(r"\b(?:load|store)\.ugm\.d(?:8|16)(?:u32|s32|u16|s16)?\b", lsc_txt, re.IGNORECASE))
    math_ops = len(re.findall(r"\bmath(?:\.[a-z0-9_]+|\s+(?:exp|inv|rsq|sqrt|log|sin|cos|pow|fdiv|intdiv)\b)", code_txt, re.IGNORECASE))
    ieee_div_prescale = len(re.findall(r"\b0x64000000:ud\b", code_txt, re.IGNORECASE))
    math_inv_ops = len(re.findall(r"\bmath\.inv\b", code_txt, re.IGNORECASE))
    ieee_div_slowpath_ops = min(ieee_div_prescale, math_inv_ops) if (ieee_div_prescale > 0 and math_inv_ops > 0) else 0
    indirect_grf_ops = len(re.findall(r"\br\[a0\.\d+\]", code_txt, re.IGNORECASE))
    bfn_ops = len(re.findall(r"\bbfn\.0x[0-9a-f]+\b", code_txt, re.IGNORECASE))
    # Xe1 lowers 32x32 INT32 mul to `mul acc0 + mach`; Xe2/Xe3 lower to `mul acc0 + macl`.
    mach_ops = len(re.findall(r"\bma(?:ch|cl)(?:\.[a-z0-9_]+)?\s*\(", code_txt, re.IGNORECASE))
    int32_mul_emul = mach_ops
    fpu_mad_ops = len(re.findall(r"\bmad\s*\([^\n]*:(?:f|hf)\b", code_txt, re.IGNORECASE))
    swsb_sync_nops = len(re.findall(r"\bsync[\.\s]+nop\b", code_txt, re.IGNORECASE))
    swsb_sync_all = len(re.findall(r"\bsync[\.\s]+all(?:rd|wr)\b", code_txt, re.IGNORECASE))
    swsb_sync_ratio = round(swsb_sync_nops / max(1, insts), 4)
    atomic_or_ops = len(re.findall(r"\batomic_or\.ugm\b", lsc_txt, re.IGNORECASE))
    atomic_icas_ugm_ops = len(re.findall(r"\batomic_icas\.ugm\b", lsc_txt, re.IGNORECASE))
    atomic_icas_slm_ops = len(re.findall(r"\batomic_icas\.slm\b", lsc_txt, re.IGNORECASE))
    atomic_icas_ops = atomic_icas_ugm_ops + atomic_icas_slm_ops
    atomic_fadd_ops = len(
        re.findall(r"\batomic_fadd\.(?:ugm|slm)\b|\b(?:slm|ugm)\s+MsgDesc:\s*\(\s*atomic_fadd\b", lsc_txt, re.IGNORECASE)
    )
    slm_d32x8t_ops = len(re.findall(r"\bload\.slm\.d32x8t\b", lsc_txt, re.IGNORECASE))
    scalar_slm_d32_ops = len(re.findall(r"\bload\.slm\.d32(?:\.|\s|$)", lsc_txt, re.IGNORECASE))
    has_dpas_flag = bool(zm.get("has_dpas") or dpas > 0)
    xmx_slm_d32x8t_ops = slm_d32x8t_ops if has_dpas_flag else 0
    xmx_scalar_slm_d32_ops = scalar_slm_d32_ops if (has_dpas_flag and scalar_slm_d32_ops >= 8) else 0
    xmx_sfu_clash_ops = math_ops if (dpas >= 8 and math_ops >= 4) else 0
    dpas_int_scale_mach_ops = int32_mul_emul if (dpas >= 4 and int32_mul_emul >= 8) else 0
    store_ugm_wt_uc_ops = len(re.findall(r"\bstore\.ugm\.[^\n]*\.(?:wt|uc)\.uc\b", lsc_txt, re.IGNORECASE))
    fence_ugm_evict_ops = len(re.findall(r"\bfence\.ugm\.(?:evict|invalidate)\b", lsc_txt, re.IGNORECASE))
    block2d_ops = len(re.findall(r"\b(?:load|store)_block2d\.ugm\b", lsc_txt, re.IGNORECASE))
    slm_pow2_rounded = xe_slm_allocated_bytes(resolved_arch, slm_bytes) if slm_bytes > 0 else 0
    slm_pow2_cliff = 0
    if is_xe_slm_pow2_cliff(resolved_arch, slm_bytes):
        slm_pow2_cliff = slm_pow2_rounded - slm_bytes if slm_pow2_rounded > slm_bytes else slm_bytes

    return {
        "source": source,
        "arch": resolved_arch,
        "kernel": real_name,
        "display_name": display_name,
        "simd": simd,
        "grf": grf,
        "eu_thread_count": eu_thread_count,
        "slm_bytes": slm_bytes,
        "slm_pow2_rounded": slm_pow2_rounded,
        "slm_pow2_cliff": slm_pow2_cliff,
        "spill_mem_bytes": spill_mem_bytes,
        "private_mem_bytes": private_mem_bytes,
        "asm_private_ops": asm_private_ops,
        "instructions": insts,
        "spills": spills,
        "asm_spill_ops": asm_spill_ops,
        "spill_stores": asm_spill_stores,
        "spill_loads": asm_spill_loads,
        "fills": fills,
        "dpas": dpas,
        "dpasw": dpasw,
        "dpas_low_rcount_ops": dpas_low_rcount_ops,
        "dpas_int8": dpas_int8,
        "dpas_int4": dpas_int4,
        "dpas_int2": dpas_int2,
        "dpas_fp16": dpas_fp16,
        "dpas_bf16": dpas_bf16,
        "dpas_tf32": dpas_tf32,
        "dpas_fp8": dpas_fp8,
        "dpas_fp4": dpas_fp4,
        "dpas_f16_acc": dpas_f16_acc,
        "dpas_bf16_acc": dpas_bf16_acc,
        "dpas_dummy_null_src_ops": dpas_dummy_null_src_ops,
        "dpas_asymmetric_wide_a_ops": dpas_asymmetric_wide_a_ops,
        "dpas_dtypes": dpas_dtypes,
        "has_dpas": has_dpas_flag,
        "dp4a": dp4a,
        "fp64_ops": fp64_ops,
        "sends": sends,
        "barriers": bars,
        "byte_slm_ops": byte_slm,
        "slm_d16_ops": slm_d16,
        "scalar_ugm_byte_d16_ops": scalar_ugm_byte_d16_ops,
        "xmx_slm_d32x8t_ops": xmx_slm_d32x8t_ops,
        "xmx_scalar_slm_d32_ops": xmx_scalar_slm_d32_ops,
        "xmx_sfu_clash_ops": xmx_sfu_clash_ops,
        "dpas_int_scale_mach_ops": dpas_int_scale_mach_ops,
        "store_ugm_wt_uc_ops": store_ugm_wt_uc_ops,
        "fence_ugm_evict_ops": fence_ugm_evict_ops,
        "block2d_ops": block2d_ops,
        "math_sfu_ops": math_ops,
        "ieee_div_slowpath_ops": ieee_div_slowpath_ops,
        "indirect_grf_ops": indirect_grf_ops,
        "bfn_ops": bfn_ops,
        "int32_mul_emul_ops": int32_mul_emul,
        "fpu_mad_ops": fpu_mad_ops,
        "swsb_sync_nops": swsb_sync_nops,
        "swsb_sync_all": swsb_sync_all,
        "swsb_sync_ratio": swsb_sync_ratio,
        "atomic_or_ops": atomic_or_ops,
        "atomic_icas_ugm_ops": atomic_icas_ugm_ops,
        "atomic_icas_slm_ops": atomic_icas_slm_ops,
        "atomic_icas_ops": atomic_icas_ops,
        "atomic_fadd_ops": atomic_fadd_ops,
        "raw_lines": lines,
    }


def _demangle_batch(names: list[str], *, find_bin_fn: Callable[[str], str | None] = _find_bin) -> dict[str, str]:
    mangled = sorted({n for n in names if n.startswith("_Z")})
    if not mangled:
        return {}
    cppfilt = find_bin_fn("c++filt")
    if not cppfilt:
        return {}
    try:
        p = subprocess.run([cppfilt], input="\n".join(mangled) + "\n", capture_output=True, text=True, timeout=15, check=False)
        if p.returncode == 0:
            lines = p.stdout.splitlines()
            if len(lines) == len(mangled):
                return {m: d.strip() for m, d in zip(mangled, lines, strict=True)}
    except Exception:
        pass
    return {}


def _disasm_with_ocloc(
    ocloc: str,
    bin_path: Path,
    dump_dir: Path,
    preferred_arch: str | None = None,
    *,
    run_cmd_fn: Callable[..., Any] = run_cmd,
) -> bool:
    """Disassemble a ZEBin ELF across Xe1/Xe2/Xe3/PVC arch tags until `.asm` files appear."""
    order: list[str] = []
    if preferred_arch:
        order.append(preferred_arch)
    for arch in _OCLOC_DISASM_ARCHS:
        if arch not in order:
            order.append(arch)
    for arch in order:
        run_cmd_fn([ocloc, "disasm", "-file", str(bin_path), "-device", arch, "-dump", str(dump_dir)], timeout=60)
        if any(dump_dir.rglob("*.asm")):
            return True
    return False


def _extract_aot_zebins_from_elf(
    host_elf: Path,
    ocloc: str,
    preferred_arch: str | None = None,
    *,
    run_cmd_fn: Callable[..., Any] = run_cmd,
    find_bin_fn: Callable[[str], str | None] = _find_bin,
) -> list[dict[str, Any]]:
    """Extract & disassemble AOT Intel GPU ZEBin ELFs (e_machine=205/EM_INTELGT) embedded in SYCL offload sections."""
    objcopy = find_bin_fn("objcopy")
    readelf = find_bin_fn("readelf")
    if not objcopy or not readelf or not host_elf.is_file():
        return []
    r_sec = run_cmd_fn([readelf, "-SW", str(host_elf)], timeout=20)
    if r_sec.returncode != 0:
        return []
    offload_secs: list[str] = []
    for ln in (r_sec.stdout or "").splitlines():
        m = re.search(r"\s(__CLANG_OFFLOAD_BUNDLE__[^\s]*spir64_gen[^\s]*|\.tgkrnl[^\s]*|\.sycl_offload[^\s]*)\s", ln)
        if m:
            offload_secs.append(m.group(1))
    if not offload_secs:
        return []

    kernels: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="xe_aot_disasm_") as td:
        tdir = Path(td)
        z_idx = 0
        for s_idx, sec in enumerate(offload_secs):
            raw_sec = tdir / f"sec_{s_idx}.bin"
            rd = run_cmd_fn([objcopy, "--dump-section", f"{sec}={raw_sec}", str(host_elf)], timeout=30)
            if rd.returncode != 0 or not raw_sec.is_file():
                continue
            data = raw_sec.read_bytes()
            pos = 0
            n_len = len(data)
            while True:
                i = data.find(b"\x7fELF", pos)
                if i < 0 or i + 64 > n_len:
                    break
                ei_class = data[i + 4]
                e_type, e_mach = struct.unpack_from("<HH", data, i + 16)
                if ei_class == 2 and (e_mach == 205 or e_type >= 0xFF00):
                    e_shoff = struct.unpack_from("<Q", data, i + 40)[0]
                    e_shentsize, e_shnum = struct.unpack_from("<HH", data, i + 58)
                    elf_sz = e_shoff + e_shentsize * e_shnum
                    if 64 <= elf_sz <= n_len - i:
                        zf = tdir / f"zebin_{z_idx}.bin"
                        zf.write_bytes(data[i : i + elf_sz])
                        sub = tdir / f"dis_{z_idx}"
                        sub.mkdir(exist_ok=True)
                        _disasm_with_ocloc(ocloc, zf, sub, preferred_arch=preferred_arch, run_cmd_fn=run_cmd_fn)
                        kernels.extend(_collect_asm_dir(sub, "aot_zebin_disasm", arch=preferred_arch, find_bin_fn=find_bin_fn))
                        z_idx += 1
                        pos = i + elf_sz
                        continue
                pos = i + 4
    return kernels


def _collect_asm_dir(
    search_dir: Path,
    source_tag: str,
    *,
    arch: str | None = None,
    find_bin_fn: Callable[[str], str | None] = _find_bin,
) -> list[dict[str, Any]]:
    kernels: list[dict[str, Any]] = []
    ze_by_dir: dict[Path, dict[str, dict[str, Any]]] = {}
    for zf in sorted(search_dir.rglob(".ze_info")):
        ze_by_dir[zf.parent] = _parse_ze_info(zf)
    for asm_file in sorted(search_dir.rglob("*.asm")):
        kname = _normalize_kernel_name(asm_file.stem)
        if kname == "Intel_Symbol_Table_Void_Program":
            continue
        txt = asm_file.read_text(encoding="utf-8", errors="ignore")
        zm = (ze_by_dir.get(asm_file.parent) or {}).get(kname)
        kernels.append(_parse_xe_asm_block(kname, txt, source_tag, ze_meta=zm, arch=arch))
    dmap = _demangle_batch([k["kernel"] for k in kernels], find_bin_fn=find_bin_fn)
    for k in kernels:
        if k["kernel"] in dmap:
            k["display_name"] = dmap[k["kernel"]]
    return kernels


def collect_xe_isa(
    *,
    dump_dir: Path | None = None,
    cmd_argv: list[str] | None = None,
    backend: str = "auto",
    arch: str | None = None,
    timeout_secs: int = 180,
    run_cmd_fn: Callable[..., Any] = run_cmd,
    find_bin_fn: Callable[[str], str | None] = _find_bin,
) -> tuple[Path, list[dict[str, Any]]]:
    """Capture (if cmd_argv given) and parse all Intel Xe ISA shaders/kernels (IGC `.asm`, ocloc `.bin`+`.ze_info`, Mesa ANV)."""
    work_dir = dump_dir
    mesa_log: Path | None = None
    if cmd_argv:
        work_dir = work_dir or Path(tempfile.mkdtemp(prefix="xe_isa_"))
        work_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        if backend in ("auto", "sycl", "l0", "ocl"):
            env["IGC_ShaderDumpEnable"] = "1"
            env["IGC_DumpToCustomDir"] = str(work_dir)
        if backend in ("auto", "vulkan", "mesa"):
            env["MESA_SHADER_CACHE_DISABLE"] = "true"
            env["INTEL_DEBUG"] = "cs"
        mesa_log = work_dir / "mesa_cs_dump.log"
        with mesa_log.open("w", encoding="utf-8") as mf:
            subprocess.run(cmd_argv, env=env, stdout=mf, stderr=subprocess.STDOUT, text=True, timeout=timeout_secs, check=False)

    if not work_dir or not work_dir.exists():
        raise RuntimeError("Provide `--dump-dir DIR` (or `.bin` file) or a command after `--`.")

    kernels: list[dict[str, Any]] = []
    if work_dir.is_file():
        ocloc = find_bin_fn("ocloc")
        if not ocloc:
            raise RuntimeError("`ocloc` not found to disassemble binary input.")
        if work_dir.suffix.lower() == ".bin":
            with tempfile.TemporaryDirectory(prefix="xe_disasm_") as td:
                tpath = Path(td)
                _disasm_with_ocloc(ocloc, work_dir, tpath, preferred_arch=arch, run_cmd_fn=run_cmd_fn)
                kernels.extend(_collect_asm_dir(tpath, "ocloc_disasm", arch=arch, find_bin_fn=find_bin_fn))
            return work_dir, kernels
        kernels.extend(_extract_aot_zebins_from_elf(work_dir, ocloc, preferred_arch=arch, run_cmd_fn=run_cmd_fn, find_bin_fn=find_bin_fn))
        return work_dir, kernels

    kernels.extend(_collect_asm_dir(work_dir, "igc_asm", arch=arch, find_bin_fn=find_bin_fn))

    if not kernels:
        ocloc = find_bin_fn("ocloc")
        bins = sorted(work_dir.rglob("*.bin"))
        if ocloc and bins:
            with tempfile.TemporaryDirectory(prefix="xe_disasm_") as td:
                for idx, bf in enumerate(bins[:16]):
                    sub = Path(td) / f"b_{idx}"
                    sub.mkdir(parents=True, exist_ok=True)
                    _disasm_with_ocloc(ocloc, bf, sub, preferred_arch=arch, run_cmd_fn=run_cmd_fn)
                    kernels.extend(_collect_asm_dir(sub, "ocloc_disasm", arch=arch, find_bin_fn=find_bin_fn))

    log_files = [mesa_log] if (mesa_log and mesa_log.is_file()) else sorted(work_dir.glob("*mesa*.log"))
    for lf in log_files:
        if lf is None or not lf.is_file():
            continue
        txt = lf.read_text(encoding="utf-8", errors="ignore")
        blocks = re.split(r"(?=Native code for unnamed compute shader|SIMD\d+ shader:)", txt)
        for idx, blk in enumerate(blocks):
            if "Native code for" not in blk and "SIMD" not in blk:
                continue
            if "send" not in blk and "instructions" not in blk:
                continue
            kernels.append(_parse_xe_asm_block(f"{lf.stem}#cs_{idx}", blk, "mesa_anv_cs", arch=arch))

    if not kernels and cmd_argv:
        exe_cand = Path(cmd_argv[0])
        if not exe_cand.is_file():
            w = shutil.which(cmd_argv[0])
            if w:
                exe_cand = Path(w)
        ocloc = find_bin_fn("ocloc")
        if exe_cand.is_file() and ocloc:
            kernels.extend(_extract_aot_zebins_from_elf(exe_cand, ocloc, preferred_arch=arch, run_cmd_fn=run_cmd_fn, find_bin_fn=find_bin_fn))
    return work_dir, kernels

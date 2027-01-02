"""Intel Xe ISA inspection, declarative verification, source/binary audit, ocloc cross-rung matrix, sanitize & hygiene."""
from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .common import atomic_write_json, run_cmd
from .config_loader import load_xe_isa_gates_cfg
from .xe_caps import (
    XE_DISASM_PROBE_ORDER,
    XE_FALLBACK_ARCH,
    XE_RUNG_PROFILES,
    estimate_xe_occupancy,
    get_xe_arch_caps,
    is_xe_slm_pow2_cliff,
    resolve_xe_rungs,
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


def _parse_xe_asm_block(
    name: str,
    txt: str,
    source: str,
    ze_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    zm = ze_meta or {}
    # Extract real kernel name & GRF count from IGC_ShaderDumpEnable `.asm` headers (`//.kernel foo`, `numGRF=128`).
    m_kern = re.search(r"^//\.kernel\s+(\S+)", txt, re.MULTILINE)
    real_name = m_kern.group(1).strip() if m_kern else name
    display_name = f"{real_name} [{name}]" if (m_kern and real_name != name and "entry_" in name) else real_name

    # Strip full-line `//` comments (so `//.spill flag store 1` or compiler option headers never trigger false spills).
    # For `code_txt`, strip inline `//` comments everywhere; for `lsc_txt`, preserve the trailing `// wr:...; <LSC op>`
    # annotation ONLY on `send*` lines (where ocloc/IGA emits decoded `load.ugm.*`, `store.slm.*`, `atomic_*.ugm`, etc.).
    lines = txt.splitlines()
    code_lines: list[str] = []
    lsc_lines: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith(("//", "#", ";")):
            continue
        code_part = ln.split("//", 1)[0]
        if code_part.strip():
            code_lines.append(code_part)
            if re.search(r"\bsend[cs]?(?:\.[a-z0-9_]+)?\b", code_part, re.IGNORECASE):
                lsc_lines.append(ln)
            else:
                lsc_lines.append(code_part)
    code_txt = "\n".join(code_lines)
    lsc_txt = "\n".join(lsc_lines)

    # Match hardware spills in BOTH raw opcodes (code_txt) and decoded send comments (lsc_txt):
    # - Xe1 (DG2/MTL/ARL): `send.dc0 ... // ... hword scratch block write/read`
    # - Xe2/Xe3/PVC (BMG/LNL/PTL/PVC): `send.ugm ... // ... (load|store).ugm.<dt>.a32.ss[...]`
    xe1_spill_stores = len(re.findall(r"\bhword\s+scratch\s+(?:block\s+)?write\b", lsc_txt, re.IGNORECASE))
    xe1_spill_loads = len(re.findall(r"\bhword\s+scratch\s+(?:block\s+)?read\b", lsc_txt, re.IGNORECASE))
    xe2_spill_stores = len(re.findall(r"\bstore\.ugm\.[^\n]*\.ss\[", lsc_txt, re.IGNORECASE))
    xe2_spill_loads = len(re.findall(r"\bload\.ugm\.[^\n]*\.ss\[", lsc_txt, re.IGNORECASE))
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
        w16 = len(re.findall(r"\(16\|M(?:0|16)\)", code_txt))
        w8 = len(re.findall(r"\(8\|M0\)", code_txt))
        if w16 > 0 and w16 >= w8:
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
    bars = len(re.findall(r"\bsync[\.\s]+bar\b|\bbarrier\b", code_txt, re.IGNORECASE))
    byte_slm = len(re.findall(r"(?:send\.slm|load\.slm|store\.slm)[^\n]*\.(?:d8(?:u32|u16|s32)?|b)\b", lsc_txt, re.IGNORECASE))
    slm_d16 = len(re.findall(r"(?:send\.slm|load\.slm|store\.slm)[^\n]*\.d16(?:u32|u16)?\b", lsc_txt, re.IGNORECASE))
    scalar_ugm_byte_d16_ops = len(re.findall(r"\b(?:load|store)\.ugm\.d(?:8|16)(?:u32|s32|u16|s16)?\b", lsc_txt, re.IGNORECASE))
    math_ops = len(re.findall(r"\bmath(?:\.[a-z0-9_]+|\s+(?:exp|inv|rsq|sqrt|log|sin|cos|pow|fdiv|intdiv)\b)", code_txt, re.IGNORECASE))
    ieee_div_prescale = len(re.findall(r"\b0x64000000:ud\b", code_txt, re.IGNORECASE))
    math_inv_ops = len(re.findall(r"\bmath\.inv\b", code_txt, re.IGNORECASE))
    ieee_div_slowpath_ops = min(ieee_div_prescale, math_inv_ops) if (ieee_div_prescale > 0 and math_inv_ops > 0) else 0
    indirect_grf_ops = len(re.findall(r"\br\[a0\.\d+\]", code_txt, re.IGNORECASE))
    bfn_ops = len(re.findall(r"\bbfn\.0x[0-9a-f]+\b", code_txt, re.IGNORECASE))
    mach_ops = len(re.findall(r"\bmach(?:\.[a-z0-9_]+)?\s*\(", code_txt, re.IGNORECASE))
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
    # DG2 rounds SLM/WG up to power-of-2 hardware tiers (config/xe/rungs.toml): flag narrow overhangs or >32 KiB.
    slm_pow2_rounded = xe_slm_allocated_bytes(XE_FALLBACK_ARCH, slm_bytes) if slm_bytes > 0 else 0
    slm_pow2_cliff = 0
    if is_xe_slm_pow2_cliff(XE_FALLBACK_ARCH, slm_bytes):
        slm_pow2_cliff = slm_pow2_rounded - slm_bytes if slm_pow2_rounded > slm_bytes else slm_bytes

    return {
        "source": source,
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


def _demangle_batch(names: list[str]) -> dict[str, str]:
    mangled = sorted({n for n in names if n.startswith("_Z")})
    if not mangled:
        return {}
    cppfilt = _find_bin("c++filt")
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


_OCLOC_DISASM_ARCHS = XE_DISASM_PROBE_ORDER


def _disasm_with_ocloc(ocloc: str, bin_path: Path, dump_dir: Path, preferred_arch: str | None = None) -> bool:
    """Disassemble a ZEBin ELF across Xe1/Xe2/Xe3/PVC arch tags until `.asm` files appear."""
    order: list[str] = []
    if preferred_arch:
        order.append(preferred_arch)
    for arch in _OCLOC_DISASM_ARCHS:
        if arch not in order:
            order.append(arch)
    for arch in order:
        run_cmd([ocloc, "disasm", "-file", str(bin_path), "-device", arch, "-dump", str(dump_dir)], timeout=60)
        if any(dump_dir.rglob("*.asm")):
            return True
    return False


def _extract_aot_zebins_from_elf(host_elf: Path, ocloc: str, preferred_arch: str | None = None) -> list[dict[str, Any]]:
    """Extract & disassemble AOT Intel GPU ZEBin ELFs (e_machine=205/EM_INTELGT) embedded in SYCL offload sections."""
    objcopy = _find_bin("objcopy")
    readelf = _find_bin("readelf")
    if not objcopy or not readelf or not host_elf.is_file():
        return []
    r_sec = run_cmd([readelf, "-SW", str(host_elf)], timeout=20)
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
            rd = run_cmd([objcopy, "--dump-section", f"{sec}={raw_sec}", str(host_elf)], timeout=30)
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
                        _disasm_with_ocloc(ocloc, zf, sub, preferred_arch=preferred_arch)
                        kernels.extend(_collect_asm_dir(sub, "aot_zebin_disasm"))
                        z_idx += 1
                        pos = i + elf_sz
                        continue
                pos = i + 4
    return kernels


def _collect_asm_dir(search_dir: Path, source_tag: str) -> list[dict[str, Any]]:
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
        kernels.append(_parse_xe_asm_block(kname, txt, source_tag, ze_meta=zm))
    dmap = _demangle_batch([k["kernel"] for k in kernels])
    for k in kernels:
        if k["kernel"] in dmap:
            k["display_name"] = dmap[k["kernel"]]
    return kernels


def collect_xe_isa(
    *,
    dump_dir: Path | None = None,
    cmd_argv: list[str] | None = None,
    backend: str = "auto",
    timeout_secs: int = 180,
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
        ocloc = _find_bin("ocloc")
        if not ocloc:
            raise RuntimeError("`ocloc` not found to disassemble binary input.")
        if work_dir.suffix.lower() == ".bin":
            with tempfile.TemporaryDirectory(prefix="xe_disasm_") as td:
                tpath = Path(td)
                _disasm_with_ocloc(ocloc, work_dir, tpath)
                kernels.extend(_collect_asm_dir(tpath, "ocloc_disasm"))
            return work_dir, kernels
        # Host ELF binary with embedded AOT SYCL offload bundle
        kernels.extend(_extract_aot_zebins_from_elf(work_dir, ocloc))
        return work_dir, kernels

    kernels.extend(_collect_asm_dir(work_dir, "igc_asm"))

    if not kernels:
        ocloc = _find_bin("ocloc")
        bins = sorted(work_dir.rglob("*.bin"))
        if ocloc and bins:
            with tempfile.TemporaryDirectory(prefix="xe_disasm_") as td:
                for idx, bf in enumerate(bins[:16]):
                    sub = Path(td) / f"b_{idx}"
                    sub.mkdir(parents=True, exist_ok=True)
                    _disasm_with_ocloc(ocloc, bf, sub)
                    kernels.extend(_collect_asm_dir(sub, "ocloc_disasm"))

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
            kernels.append(_parse_xe_asm_block(f"{lf.stem}#cs_{idx}", blk, "mesa_anv_cs"))

    # AOT SYCL binaries do not JIT at runtime (IGC_ShaderDumpEnable dumps 0 .asm files);
    # automatically extract embedded EM_INTELGT ZEBins from cmd_argv[0]!
    if not kernels and cmd_argv:
        exe_cand = Path(cmd_argv[0])
        if not exe_cand.is_file():
            w = shutil.which(cmd_argv[0])
            if w:
                exe_cand = Path(w)
        ocloc = _find_bin("ocloc")
        if exe_cand.is_file() and ocloc:
            kernels.extend(_extract_aot_zebins_from_elf(exe_cand, ocloc))
    return work_dir, kernels


def xe_isa_inspect(
    *,
    dump_dir: Path | None = None,
    cmd_argv: list[str] | None = None,
    kernel_re: str | None = None,
    grep_re: str | None = None,
    context: int = 2,
    resources_only: bool = False,
    backend: str = "auto",
    json_out: Path | None = None,
) -> dict[str, Any]:
    work_dir, kernels = collect_xe_isa(dump_dir=dump_dir, cmd_argv=cmd_argv, backend=backend)
    kre = re.compile(kernel_re, re.IGNORECASE) if kernel_re else None
    gre = re.compile(grep_re, re.IGNORECASE) if grep_re else None
    matched = []
    for k in kernels:
        if kre and not kre.search(k["kernel"]):
            continue
        item = {key: val for key, val in k.items() if key != "raw_lines"}
        if not resources_only:
            lines = k["raw_lines"]
            if gre:
                snips = []
                for idx, ln in enumerate(lines):
                    if gre.search(ln):
                        lo = max(0, idx - context)
                        hi = min(len(lines), idx + context + 1)
                        snips.append({"line": idx + 1, "context": lines[lo:hi]})
                item["matches"] = snips[:40]
            else:
                item["preview"] = lines[:60]
        matched.append(item)
    res = {"kind": "xe_isa_inspect", "dump_dir": str(work_dir), "total_kernels": len(kernels), "matched_kernels": len(matched), "kernels": matched[:30]}
    if json_out:
        atomic_write_json(json_out, res)
    return res


def xe_isa_verify(
    *,
    dump_dir: Path | None = None,
    cmd_argv: list[str] | None = None,
    expect: list[str],
    kernel_re: str | None = None,
    backend: str = "auto",
    json_out: Path | None = None,
) -> dict[str, Any]:
    unknown = [r for r in expect if r not in _XE_ISA_RULES]
    if unknown:
        raise RuntimeError(f"Unknown Xe ISA rule(s): {unknown}. Available: {sorted(_XE_ISA_RULES)}")
    work_dir, kernels = collect_xe_isa(dump_dir=dump_dir, cmd_argv=cmd_argv, backend=backend)
    kre = re.compile(kernel_re, re.IGNORECASE) if kernel_re else None
    selected = [k for k in kernels if (not kre or kre.search(k["kernel"]) or kre.search(k.get("display_name") or ""))]
    failures: list[dict[str, Any]] = []
    if not selected:
        failures.append({"kernel": "*", "rule": "NON_EMPTY_KERNELS", "msg": "0 Xe kernels matched (fail-closed)."})
    for k in selected:
        for rname in expect:
            spec = _XE_ISA_RULES[rname]
            val = k.get(spec["field"])
            kind = spec["kind"]
            if (kind == "forbid_field_gt0" and (val or 0) > 0) or (kind == "require_field_gt0" and not (val and val > 0)):
                failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": spec["desc"]})
            elif kind == "require_min" and (val is None or val < spec["min"]):
                msg = spec["desc"]
                if rname == "simd16" and k.get("has_dpas") and val == 8:
                    msg += " [HINT: kernel uses DG2 XMX dpas/dpasw which is natively SIMD8 on acm-g10/g11; pass `simd8_xmx` instead]"
                failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": msg})
            elif kind == "require_max" and (val is not None and val > spec["max"]):
                failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": spec["desc"]})
            elif kind == "simd8_xmx":
                req = 8 if k.get("has_dpas") else 16
                if val is None or val < req:
                    failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": f"SIMD{val} < required SIMD{req} ({'XMX' if k.get('has_dpas') else 'XVE'})."})
            elif kind == "forbid_dp4a_only" and (k.get("dp4a") or 0) > 0 and not k.get("has_dpas"):
                failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": spec["desc"]})
    res = {
        "kind": "xe_isa_verify",
        "passed": len(failures) == 0,
        "dump_dir": str(work_dir),
        "checked_kernels": len(selected),
        "rules": expect,
        "failures": failures[:50],
    }
    if json_out:
        atomic_write_json(json_out, res)
    return res


def xe_audit(
    *,
    dump_dir: Path | None = None,
    src_dirs: list[Path] | None = None,
    cmd_argv: list[str] | None = None,
    ban_regex: str | None = None,
    target_alchemist: bool = True,
    backend: str = "auto",
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Full Intel Xe binary/ISA + SYCL/Vulkan source audit emitting canonical `kind=xe_audit` JSON for `triage`."""
    spills: list[dict[str, Any]] = []
    dg2_block2d_errors: list[dict[str, Any]] = []
    private_mem_warns: list[dict[str, Any]] = []
    fp64_warns: list[dict[str, Any]] = []
    smem_bw_warns: list[dict[str, Any]] = []
    slm_d16_warns: list[dict[str, Any]] = []
    xmx_d32x8t_warns: list[dict[str, Any]] = []
    store_ugm_wt_uc_warns: list[dict[str, Any]] = []
    fence_ugm_evict_warns: list[dict[str, Any]] = []
    ieee_div_warns: list[dict[str, Any]] = []
    indirect_grf_warns: list[dict[str, Any]] = []
    low_rcount_dpas_warns: list[dict[str, Any]] = []
    xmx_scalar_slm_warns: list[dict[str, Any]] = []
    dpas_spill_try_dpasw_warns: list[dict[str, Any]] = []
    dummy_dpas_bloat_warns: list[dict[str, Any]] = []
    asymmetric_wide_a_dpas_warns: list[dict[str, Any]] = []
    xmx_sfu_clash_warns: list[dict[str, Any]] = []
    dpas_int_scale_mach_warns: list[dict[str, Any]] = []
    atomic_cas_warns: list[dict[str, Any]] = []
    scalar_ugm_warns: list[dict[str, Any]] = []
    slm_pow2_cliff_warns: list[dict[str, Any]] = []
    sfu_warns: list[dict[str, Any]] = []
    int32_mul_warns: list[dict[str, Any]] = []
    dp4a_trap_warns: list[dict[str, Any]] = []
    swsb_stall_warns: list[dict[str, Any]] = []
    coissue_hints: list[dict[str, Any]] = []
    isa_kernels: list[dict[str, Any]] = []
    used_dir: str | None = None

    if dump_dir or cmd_argv:
        work_dir, kernels = collect_xe_isa(dump_dir=dump_dir, cmd_argv=cmd_argv, backend=backend)
        used_dir = str(work_dir)
        for k in kernels:
            disp = k.get("display_name") or k["kernel"]
            summary = {key: val for key, val in k.items() if key != "raw_lines"}
            isa_kernels.append(summary)
            if (k.get("spills") or 0) > 0:
                stack_b = int(k.get("spill_mem_bytes") or (k["spills"] * 32))
                priv_b = int(k.get("private_mem_bytes") or 0)
                spills.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "stack": stack_b,
                    "local": priv_b if priv_b > 0 else stack_b,
                    "reg": k.get("grf") or 0,
                    "stack_frame_bytes": stack_b,
                    "private_mem_bytes": priv_b,
                    "spill_stores": k["spills"],
                    "spill_loads": k.get("fills") or k["spills"],
                    "simd": k.get("simd"),
                    "grf": k.get("grf"),
                })
                if (k.get("dpas") or 0) > 0 and (k.get("dpasw") or 0) == 0 and int(k.get("grf") or 0) == 128:
                    dpas_spill_try_dpasw_warns.append({
                        "symbol": k["kernel"],
                        "display_name": disp,
                        "spill_bytes": stack_b,
                        "dpas_ops": int(k["dpas"]),
                        "grf": 128,
                        "simd": k.get("simd"),
                        "advice": "128-GRF XMX dpas kernel spills to scratch without using split dpasw: switch A-tile loads to dpasw (split_matrix_mad) to halve A-matrix GRFs (0 B spill, +10.8% on 4x2 tiles) while keeping 8 threads/EU and free <=8-FMA/dpasw co-issue instead of dropping to 256-GRF.",
                    })
            if (k.get("private_mem_bytes") or 0) > 0:
                private_mem_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "private_mem_bytes": int(k["private_mem_bytes"]),
                    "spill_mem_bytes": int(k.get("spill_mem_bytes") or 0),
                    "grf": k.get("grf"),
                    "simd": k.get("simd"),
                    "advice": "Per-thread scratch/private array (private_size > 0 in .ze_info) allocates HBM/GDDR6 scratch traffic; replace dynamic/indexed local arrays with SLM or subgroup shuffles/registers.",
                })
            if target_alchemist and (k.get("fp64_ops") or 0) > 0:
                fp64_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "fp64_ops": k["fp64_ops"],
                    "advice": "Alchemist DG2 (A750/A770) has NO native FP64 hardware; FP64 triggers emulation or ocloc AOT failure.",
                })
            if target_alchemist and (k.get("block2d_ops") or 0) > 0:
                dg2_block2d_errors.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "block2d_ops": int(k["block2d_ops"]),
                    "simd": k.get("simd"),
                    "advice": "Alchemist DG2 (acm-g10/g11) has NO hardware load_block2d/store_block2d (Xe-HPC/Xe2+ only); IGC 26.44 compiles ESIMD lsc_load_2d silently and hangs DG2 CCS0 (Engine reset). Replace with 1D lsc_block_load or restrict to Xe2/Xe3 (--no-alchemist).",
                })
            if (k.get("byte_slm_ops") or 0) > 0:
                smem_bw_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "lds_byte_ops": k["byte_slm_ops"],
                    "sts_byte_ops": 0,
                    "advice": "Replace byte-wide SLM loads/stores (536 GB/s) with packed uint/uint4 vector SLM ops (2530 GB/s; 4.7x faster on Xe1).",
                })
            if (k.get("slm_d16_ops") or 0) > 0:
                slm_d16_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "slm_d16_ops": k["slm_d16_ops"],
                    "advice": "Narrow 16-bit SLM loads/stores (load.slm.d16 / store.slm.d16, e.g. local_accessor<half,1>); pack 2x/8x halves into uint/uint4 for full 2530 GB/s Xe1 SLM bandwidth.",
                })
            if (k.get("xmx_slm_d32x8t_ops") or 0) >= 4:
                xmx_d32x8t_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "xmx_slm_d32x8t_ops": k["xmx_slm_d32x8t_ops"],
                    "advice": "XMX kernel emits narrow load.slm.d32x8t (e.g. joint_matrix BN_LD=65 stride padding, -6.7% vs 64); pack B into VNNI-tile [sub][n_blk][p][n_loc] for load.slm.d32x32t (+14.3%).",
                })
            if (k.get("store_ugm_wt_uc_ops") or 0) > 0:
                store_ugm_wt_uc_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "store_ugm_wt_uc_ops": k["store_ugm_wt_uc_ops"],
                    "advice": "Uncached/write-through LSC store (store.ugm.{wt,uc}.uc) breaks write-combining on Xe1 (71-72 vs 236 GB/s wb.wb, 3.3x slower); use wb.wb, st.wb, or st.uc.",
                })
            if (k.get("fence_ugm_evict_ops") or 0) > 0:
                fence_ugm_evict_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "fence_ugm_evict_ops": k["fence_ugm_evict_ops"],
                    "advice": "Global cache flush fence.ugm.{evict,invalidate} adds ~45 us/launch on Xe1; avoid inside hot loops (and on xe KMD 7.0 it still cannot bypass stale L3 on 0u/1u/4u host USM).",
                })
            if (k.get("ieee_div_slowpath_ops") or 0) > 0:
                ieee_div_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "ieee_div_slowpath_ops": k["ieee_div_slowpath_ops"],
                    "advice": "IGC emitted the 24-op IEEE FP32 division slowpath (0x64000000:ud + math.inv, 2.48x slower than native_divide; -cl-denorms-are-zero gives 1.000x). Replace hot `/` with native_divide(a,b) or -cl-fast-relaxed-math.",
                })
            if (k.get("indirect_grf_ops") or 0) > 0:
                indirect_grf_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "indirect_grf_ops": int(k["indirect_grf_ops"]),
                    "advice": "IGC lowered an un-SRA'd local array to indirect GRF indexing (r[a0.*], 5.9-7.2x slower even with .ze_info spill_size=0 and private_size=0); apply full #pragma unroll.",
                })
            if (k.get("dpas_low_rcount_ops") or 0) > 0:
                low_rcount_dpas_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "dpas_low_rcount_ops": int(k["dpas_low_rcount_ops"]),
                    "advice": "Low repeat-count XMX dpas.8x1/8x2 wastes systolic pipeline depth and risks IGC 26.44 Atomic-chain hangs in tiled GEMMs; pack 8 rows into dpas.8x8 or dpasw.8x8.",
                })
            if (k.get("xmx_scalar_slm_d32_ops") or 0) > 0:
                xmx_scalar_slm_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "xmx_scalar_slm_d32_ops": int(k["xmx_scalar_slm_d32_ops"]),
                    "advice": "XMX kernel emits >=8 scalar load.slm.d32 reads; use cl_intel_subgroup_local_block_io (intel_sub_group_block_read4/8 -> load.slm.d32x32t) for 4-5.3x fewer SLM sends.",
                })
            if (k.get("dpas_dummy_null_src_ops") or 0) >= 2:
                dummy_dpas_bloat_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "dpas_dummy_null_src_ops": int(k["dpas_dummy_null_src_ops"]),
                    "dpas_ops": int(k.get("dpas") or 0),
                    "advice": "IGC 26.44 inserted >=2 phantom self-referencing `dpas.8x8 rX null rX rX` ops (up to 20% wasted XMX cycles = -17..21% throughput on Xe1); transpose asymmetric ops to narrow-A (i4_i8/i2_i8/i2_i4) or use 2x2 distinct-(A,B) tiles.",
                })
            if (k.get("dpas_asymmetric_wide_a_ops") or 0) > 0:
                asymmetric_wide_a_dpas_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "dpas_asymmetric_wide_a_ops": int(k["dpas_asymmetric_wide_a_ops"]),
                    "simd": k.get("simd"),
                    "advice": "Xe1 SIMD8 asymmetric dpas places the wider type in A (src2) and narrower in B (src1) (e.g. i8_i4/i8_i2/i4_i2), triggering 20% phantom-dpas bloat and 4x2 spills; transpose C^T = B^T x A^T to i4_i8/i2_i8/i2_i4 (+15..26% and 0 B spill).",
                })
            if (k.get("xmx_sfu_clash_ops") or 0) > 0:
                xmx_sfu_clash_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "math_sfu_ops": int(k["xmx_sfu_clash_ops"]),
                    "dpas_ops": int(k.get("dpas") or 0),
                    "advice": "Xe1 math.* (SFU) clashes with XMX dpas/dpasw (+32..45% slowdown even at 1x SFU/dpasw, unlike CUDA MUFU); replace in-loop transcendentals with FP32 mad polynomials (<=8 FMA/dpasw = 1.001x free in 128-GRF) or bfe/TMU.",
                })
            if (k.get("dpas_int_scale_mach_ops") or 0) > 0:
                dpas_int_scale_mach_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "mach_ops": int(k["dpas_int_scale_mach_ops"]),
                    "dpas_ops": int(k.get("dpas") or 0),
                    "advice": "Xe1 XMX kernel emits >=8 emulated 32x32 mach ops alongside dpas (CUDA int16 scale fold & mad24 crash 5.35-10.64x via acc0/spills on IGC 26.44); accumulate per-group scales in FP32 via convert_float8(c) * sc (254.6 TOPS).",
                })
            if (k.get("atomic_icas_ops") or 0) > 0:
                atomic_cas_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "atomic_icas_ugm_ops": int(k.get("atomic_icas_ugm_ops") or 0),
                    "atomic_icas_slm_ops": int(k.get("atomic_icas_slm_ops") or 0),
                    "atomic_icas_ops": int(k["atomic_icas_ops"]),
                    "advice": "Software CAS atomic loop (atomic_icas.ugm/slm): 4.1-297x slower than hardware non-FTZ atomic_fadd.ugm; IGC also emulates SLM atomic_fetch_add(float) via atomic_icas.slm — reduce in subgroups or use global atomic_fadd.",
                })
            if (k.get("scalar_ugm_byte_d16_ops") or 0) > 0:
                scalar_ugm_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "scalar_ugm_byte_d16_ops": int(k["scalar_ugm_byte_d16_ops"]),
                    "advice": "Byte/16-bit global LSC loads/stores (load/store.ugm.d8u32 or d16u32: 3.1-11.3x slower than aligned uint4 on DG2 GDDR6); pack 16 B-aligned uint4/uint2.",
                })
            if (k.get("slm_pow2_cliff") or 0) > 0:
                slm_pow2_cliff_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "slm_bytes": int(k.get("slm_bytes") or 0),
                    "slm_pow2_rounded": int(k.get("slm_pow2_rounded") or 0),
                    "advice": "DG2 rounds SLM/WG up to pow2 hardware tiers (8/16/32/64 KiB): crossing a pow2 boundary by even +4 B halves WGs/Xe-core (1.56-1.93x slower), and >32 KiB drops to 1 WG/XC; trim SLM below the cliff or raise WGS to 256-512.",
                })
            if (k.get("math_sfu_ops") or 0) >= 16:
                mufu_share = round(100.0 * k["math_sfu_ops"] / max(1, int(k.get("instructions") or 1)), 2)
                sfu_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "mufu_ops": k["math_sfu_ops"],
                    "mufu_breakdown": {"xe_math": k["math_sfu_ops"]},
                    "mufu_share_pct": mufu_share,
                    "scalar_f2i_i2f_ops": 0,
                    "severity": "HIGH" if mufu_share >= 10.0 else "MEDIUM",
                    "advice": "High Xe SFU (math.*, ~1.7 TFLOPS = 7.6x slower than FP32 FMA) count; evaluate FPU/half2 polynomial or TMU bilinear LUT (499 Gsamples/s, 8-bit frac).",
                })
            if (k.get("int32_mul_emul_ops") or 0) >= 4:
                int32_mul_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "mach_ops": k["int32_mul_emul_ops"],
                    "advice": "Emulated 32x32 INT32 multiply via mach (4.88 TOPS vs 23.51 TOPS INT16 MAD on Xe1); use 16-bit indices, shifts, or FP32/INT16 math.",
                })
            if (k.get("dp4a") or 0) >= 4 and not k.get("has_dpas"):
                dp4a_trap_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "dp4a_ops": k["dp4a"],
                    "simd": k.get("simd"),
                    "advice": "XVE dp4a runs at 5.7-17.5 TOPS (10-30x slower than XMX dpas.s8 174 TOPS / dpas.s4 349 TOPS); pack into XMX dpas/dpasw (sycl/ext/intel/esimd/xmx/dpas.hpp) or use FP16/INT16 (24 TOPS) for GEMV.",
                })
            swsb_all = int(k.get("swsb_sync_all") or 0)
            if ((k.get("instructions") or 0) >= 32 and (k.get("swsb_sync_ratio") or 0.0) >= 0.18) or swsb_all >= 16:
                swsb_stall_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "swsb_sync_nops": k["swsb_sync_nops"],
                    "swsb_sync_all": swsb_all,
                    "instructions": k["instructions"],
                    "swsb_sync_ratio": k["swsb_sync_ratio"],
                    "advice": "High SWSB stall/drain density (sync.nop >=18% or sync.allrd/allwr >=16); interleave independent accumulators, reduce fence/barrier frequency, or co-issue XVE FPU mad with XMX dpas.",
                })
            if (k.get("dpas") or 0) >= 8 and (k.get("fpu_mad_ops") or 0) == 0:
                coissue_hints.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "dpas_ops": k["dpas"],
                    "dpasw_ops": k.get("dpasw") or 0,
                    "grf": k.get("grf"),
                    "advice": "XMX loop has 0 interleaved XVE FPU mad ops: Xe1 128-GRF supports 100% free XMX+XVE co-issue up to 8 SIMD8 FMAs per dpasw.8x8 (fuse dequant/scale/bias into dpas loop, and consider dpasw to halve A-matrix GRFs).",
                })
            elif (k.get("dpas") or 0) >= 8 and (k.get("fpu_mad_ops") or 0) >= 2 and int(k.get("grf") or 0) == 256:
                coissue_hints.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "dpas_ops": k["dpas"],
                    "dpasw_ops": k.get("dpasw") or 0,
                    "fpu_mad_ops": k.get("fpu_mad_ops") or 0,
                    "grf": 256,
                    "advice": "256-GRF mode (4 threads/EU) degrades XMX+XVE FPU co-issue starting at 2 FMAs/dpasw (+6.1% to +27.2% at 8 FMAs), whereas 128-GRF + dpasw (8 threads/EU) hides up to 8 FMAs/dpasw at 1.001x; shrink A-tile GRFs with dpasw to stay in 128-GRF.",
                })
        spills.sort(key=lambda w: (-int(w["stack"]), -int(w["spill_stores"]), w["display_name"]))
        dg2_block2d_errors.sort(key=lambda w: (-int(w["block2d_ops"]), w["display_name"]))
        private_mem_warns.sort(key=lambda w: (-int(w["private_mem_bytes"]), w["display_name"]))
        smem_bw_warns.sort(key=lambda w: (-int(w["lds_byte_ops"]), w["display_name"]))
        slm_d16_warns.sort(key=lambda w: (-int(w["slm_d16_ops"]), w["display_name"]))
        xmx_d32x8t_warns.sort(key=lambda w: (-int(w["xmx_slm_d32x8t_ops"]), w["display_name"]))
        store_ugm_wt_uc_warns.sort(key=lambda w: (-int(w["store_ugm_wt_uc_ops"]), w["display_name"]))
        fence_ugm_evict_warns.sort(key=lambda w: (-int(w["fence_ugm_evict_ops"]), w["display_name"]))
        ieee_div_warns.sort(key=lambda w: (-int(w["ieee_div_slowpath_ops"]), w["display_name"]))
        indirect_grf_warns.sort(key=lambda w: (-int(w["indirect_grf_ops"]), w["display_name"]))
        low_rcount_dpas_warns.sort(key=lambda w: (-int(w["dpas_low_rcount_ops"]), w["display_name"]))
        xmx_scalar_slm_warns.sort(key=lambda w: (-int(w["xmx_scalar_slm_d32_ops"]), w["display_name"]))
        dpas_spill_try_dpasw_warns.sort(key=lambda w: (-int(w["spill_bytes"]), w["display_name"]))
        dummy_dpas_bloat_warns.sort(key=lambda w: (-int(w["dpas_dummy_null_src_ops"]), w["display_name"]))
        asymmetric_wide_a_dpas_warns.sort(key=lambda w: (-int(w["dpas_asymmetric_wide_a_ops"]), w["display_name"]))
        xmx_sfu_clash_warns.sort(key=lambda w: (-int(w["math_sfu_ops"]), w["display_name"]))
        dpas_int_scale_mach_warns.sort(key=lambda w: (-int(w["mach_ops"]), w["display_name"]))
        atomic_cas_warns.sort(key=lambda w: (-int(w["atomic_icas_ops"]), w["display_name"]))
        scalar_ugm_warns.sort(key=lambda w: (-int(w["scalar_ugm_byte_d16_ops"]), w["display_name"]))
        slm_pow2_cliff_warns.sort(key=lambda w: (-int(w["slm_bytes"]), w["display_name"]))
        sfu_warns.sort(key=lambda w: (-int(w["mufu_ops"]), w["display_name"]))
        int32_mul_warns.sort(key=lambda w: (-int(w["mach_ops"]), w["display_name"]))
        dp4a_trap_warns.sort(key=lambda w: (-int(w["dp4a_ops"]), w["display_name"]))
        swsb_stall_warns.sort(key=lambda w: (-(int(w.get("swsb_sync_all") or 0) * 2 + int(w["swsb_sync_nops"])), w["display_name"]))
        coissue_hints.sort(key=lambda w: (-int(w["dpas_ops"]), w["display_name"]))

    source_ban_hits: list[dict[str, Any]] = []
    host_polling_loops: list[dict[str, Any]] = []
    usm_shared_hits: list[dict[str, Any]] = []
    fp64_src_hits: list[dict[str, Any]] = []
    xe_src_traps: list[dict[str, Any]] = []
    ban_re = re.compile(ban_regex) if ban_regex else None
    exts = {".cpp", ".hpp", ".h", ".c", ".cl", ".comp", ".glsl", ".wgsl", ".rs"}
    for sd in (src_dirs or []):
        files = [sd] if sd.is_file() else sorted(p for p in sd.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        for fp in files:
            rel = str(fp)
            file_txt = fp.read_text(encoding="utf-8", errors="ignore")
            has_cw_2pi = bool(re.search(r"\b6\.28125f?\b|\b0\.15915494", file_txt))
            local_slm_vars = (
                set(re.findall(r"\b__local\b[^;]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[|;|=)", file_txt))
                if fp.suffix.lower() in (".cl", ".cuh", ".hpp", ".h")
                else set()
            )
            static_ptrs: dict[str, tuple[int, str]] = {}
            flagged_static_lines: set[int] = set()
            loop_brace_stack: list[int] = []
            pending_loop_brace = False
            brace_depth = 0
            file_lines = file_txt.splitlines()
            for idx, ln in enumerate(file_lines, start=1):
                code_ln = ln.split("//", 1)[0]
                if fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c"):
                    if re.search(r"\b(?:for|while)\s*\(", code_ln):
                        if "{" in code_ln:
                            loop_brace_stack.append(brace_depth + 1)
                        else:
                            pending_loop_brace = True
                    elif pending_loop_brace and "{" in code_ln:
                        loop_brace_stack.append(brace_depth + 1)
                        pending_loop_brace = False
                    elif pending_loop_brace and ";" in code_ln:
                        pending_loop_brace = False
                    if loop_brace_stack and re.search(r"\bzeEventPoolCreate\s*\(", code_ln):
                        xe_src_traps.append({
                            "code": "L0_EVENT_POOL_IN_LOOP",
                            "file": rel,
                            "line": idx,
                            "snippet": ln.strip()[:140],
                            "advice": "zeEventPoolCreate inside a hot loop costs ~228 us/launch on Xe1 (110x slower than sparse nullptr); pre-allocate a reusable pool in init() or use zeEventCounterBasedCreate (2.12 us/launch, 0 resets).",
                        })
                    if (
                        (loop_brace_stack or pending_loop_brace)
                        and re.search(r"\bzeMemAllocDevice\s*\(", code_ln)
                        and re.search(r"\b(?:page|kv_block|kv_pool|paged_kv|page_table)\b", file_txt, re.IGNORECASE)
                        and "PAGED_KV_SLAB_OK" not in ln
                    ):
                        xe_src_traps.append({
                            "code": "L0_PAGED_KV_PER_PAGE_ALLOC",
                            "file": rel,
                            "line": idx,
                            "snippet": ln.strip()[:140],
                            "advice": "Allocating KV pages with separate per-page zeMemAllocDevice calls inside a loop shatters DG2 PPGTT/TLB and collapses KV=64K bandwidth 4.22-4.89x (61-71 vs 300 GB/s) plus 4.8-33.7 ms alloc tax; allocate one 2 MiB-aligned slab + integer page_table (0.99-1.02x zero tax) or annotate // PAGED_KV_SLAB_OK.",
                        })
                    brace_depth += code_ln.count("{") - code_ln.count("}")
                    while loop_brace_stack and brace_depth < loop_brace_stack[-1]:
                        loop_brace_stack.pop()
                if fp.suffix.lower() in (".cl", ".cuh", ".hpp", ".h") and "ALIGN4_OK" not in ln:
                    for m_uc in re.finditer(r"\bintel_sub_group_block_read_uc(?:2|4|8|16)?\s*\(([^)]+)\)", code_ln):
                        arg_expr = m_uc.group(1).strip()
                        m_off = re.search(r"[+\-]\s*(.+)$", arg_expr)
                        if not m_off:
                            continue
                        off_expr = m_off.group(1).strip()
                        is_const_4 = bool(re.fullmatch(r"\d+", off_expr) and (int(off_expr) % 4 == 0))
                        is_mul4 = bool(
                            re.search(r"\*\s*(?:4|8|12|16|24|32|48|64|96|128|192|256|512|1024)\b|\b(?:4|8|12|16|24|32|48|64|96|128|192|256|512|1024)\s*\*", off_expr)
                            or re.search(r"<<\s*[2-9]\b", off_expr)
                            or re.search(r"&\s*(?:~\s*3\b|0x[0-9a-fA-F]*[048cC]\b)", off_expr)
                        )
                        if not is_const_4 and not is_mul4:
                            xe_src_traps.append({
                                "code": "OPENCL_BLOCK_READ_UC_MISALIGN",
                                "file": rel,
                                "line": idx,
                                "snippet": ln.strip()[:140],
                                "advice": "intel_sub_group_block_read_uc* lowers to load.ugm.d32x32t which silently truncates non-4B-aligned byte offsets to (ptr & ~3) on Xe1 (off_b=1,2,3 corrupt silently with 0 error); enforce 4B alignment or annotate proven offsets with // ALIGN4_OK.",
                            })
                if ban_re and ban_re.search(ln):
                    source_ban_hits.append({"file": rel, "line": idx, "snippet": ln.strip()[:140]})
                if re.search(r"\bmalloc_shared\b", ln):
                    usm_shared_hits.append({"file": rel, "line": idx, "snippet": ln.strip()[:140]})
                if re.search(r"\b(usleep|nanosleep|sleep_for|sched_yield|this_thread::yield)\b", ln):
                    host_polling_loops.append({"file": rel, "line": idx, "snippet": ln.strip()[:140]})
                if target_alchemist and fp.suffix.lower() in (".cl", ".comp", ".glsl") and re.search(r"\bdouble\b", ln):
                    fp64_src_hits.append({"file": rel, "line": idx, "snippet": ln.strip()[:140]})
                if re.search(r"-ze-opt-large-register-file=0", ln):
                    xe_src_traps.append({"code": "INVALID_GRF_FLAG", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "Unrecognized OpenCL/L0 build option; use -cl-intel-128-GRF-per-thread or omit -ze-opt-large-register-file."})
                if re.search(r"ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED", code_ln):
                    xe_src_traps.append({"code": "CCS_NOOP_I915", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "On DG2 (both i915 and xe KMD 7.0 + L0 26.44), L0 compressed alloc succeeds silently (0x0) as a 0.996-1.000x no-op; verify zero-vs-random D2D ratio >1.15x before relying on Flat CCS."})
                if fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c") and re.search(r"\bzeKernelSetCacheConfig\s*\(", code_ln):
                    xe_src_traps.append({"code": "L0_CACHE_CONFIG_NOOP_DG2", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "On DG2 (xe KMD 7.0 + L0 26.44), zeKernelSetCacheConfig(LARGE_DATA|LARGE_SLM) returns 0x0 as a 1.000x no-op; L1/SLM partitioning is controlled strictly by static kernel slm_size."})
                if fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c") and re.search(r"\bzeGraphCreateExt\s*\(", code_ln):
                    xe_src_traps.append({"code": "L0_GRAPH_CREATE_UNSUPPORTED_DG2", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "zeGraphCreateExt fails with 0x78000004 (UNSUPPORTED) on DG2 L0 26.44; use pre-recorded CLOSED_REPLAY_CL (1.13 us/launch) or ZE_experimental_mutable_command_list (1.45 us/launch)."})
                if fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c") and re.search(r"\bzeCommandListAppendMemAdvise\s*\(", code_ln):
                    xe_src_traps.append({"code": "L0_MEM_ADVISE_NOOP_DG2", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "On DG2 xe KMD 7.0 + L0 26.44, zeCommandListAppendMemAdvise returns 0x0 as a silent no-op while Shared USM stays capped at ~198-201 GB/s (half GDDR6); use zeMemAllocDevice + zeMemAllocHost(0u)."})
                if (
                    fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c")
                    and re.search(r"\bzexDriverImportExternalPointer\s*\(", code_ln)
                    and "ZEX_IMPORT_DMA_ONLY_OK" not in ln
                ):
                    xe_src_traps.append({"code": "L0_ZEX_IMPORT_EU_ZERO_HAZARD", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "On DG2 xe KMD 7.0, zexDriverImportExternalPointer works for DMA AppendMemoryCopy (use MADV_HUGEPAGE for 90.8x faster import) but silently reads 0x00000000 from GPU EU kernels; use zeMemAllocHost(0u) for EU_H2D/D2H or annotate // ZEX_IMPORT_DMA_ONLY_OK."})
                if (
                    fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c")
                    and re.search(r"\bO_DIRECT\b", code_ln)
                    and re.search(r"\bzeMemAllocHost\s*\(", file_txt)
                    and not re.search(r"\bzexDriverImportExternalPointer\b|posix_memalign|ODIRECT_BOUNCE_OR_ZEXIMPORT_OK", file_txt)
                ):
                    xe_src_traps.append({"code": "L0_ODIRECT_HOST_USM_EFAULT", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "On DG2 xe KMD 7.0, O_DIRECT pread/io_uring directly into zeMemAllocHost(0u|4u) fails with errno=14 (EFAULT, 0 B read); read into mmap(ANON)+MADV_HUGEPAGE+zexDriverImportExternalPointer (zero-copy BCS0) or a 4 KiB bounce buffer, or annotate // ODIRECT_BOUNCE_OR_ZEXIMPORT_OK."})
                if (
                    fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c")
                    and re.search(r"\bmmap\s*\([^;]*\bPROT_READ\b[^;]*\bMAP_SHARED\b", code_ln)
                    and "PROT_WRITE" not in code_ln
                    and re.search(r"\bzexDriverImportExternalPointer\s*\(", file_txt)
                    and "ZEX_IMPORT_FILE_RO_OK" not in ln
                ):
                    xe_src_traps.append({"code": "L0_ZEX_IMPORT_MAP_SHARED_RO", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "On DG2 xe KMD 7.0, zexDriverImportExternalPointer rejects MAP_SHARED PROT_READ file mappings with 0x70000002 (INVALID_ARGUMENT); use MAP_PRIVATE with PROT_READ|PROT_WRITE or anonymous MADV_HUGEPAGE RAM."})
                if (
                    fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c")
                    and re.search(r"\bmmap\s*\(", code_ln)
                    and "MAP_ANONYMOUS" not in code_ln
                    and "MAP_ANON" not in code_ln
                    and re.search(r"\b(?:MADV_NORMAL|ple_[A-Za-z0-9_]*|expert[A-Za-z0-9_]*|weight[A-Za-z0-9_]*)\b", file_txt, re.IGNORECASE)
                    and not re.search(r"\b(?:MADV_RANDOM|MADV_WILLNEED|O_DIRECT|MMAP_SEQ_ACCESS_OK)\b", file_txt)
                ):
                    xe_src_traps.append({"code": "PLE_MMAP_MADV_NORMAL_AMP", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "File-backed mmap without MADV_RANDOM/MADV_WILLNEED/O_DIRECT suffers 27.8x read amplification (128 KiB readahead, 510.8 ms vs 85.4 ms zero-copy io_uring O_DIRECT or 15.4 ms T1 mlock+T2); switch to io_uring O_DIRECT + mlock or add MADV_RANDOM/WILLNEED (or annotate // MMAP_SEQ_ACCESS_OK)."})
                if (
                    fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c")
                    and re.search(r"\bzeMemAllocDevice\s*\(", code_ln)
                    and re.search(r"\b(?:zeContextEvictMemory|overcommit|vram_budget|ttm)\b", file_txt, re.IGNORECASE)
                    and not re.search(r"\b(?:zeContextMakeMemoryResident|VRAM_RESIDENCY_PIN_OK)\b", file_txt)
                ):
                    xe_src_traps.append({"code": "L0_VRAM_OVERCOMMIT_UNPINNED", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "On 8 GiB DG2 (totalSize=7,965 MiB, xe KMD 7.0), zeMemAllocDevice returns 0x0 during overcommit while silently TTM-evicting unpinned buffers (69.4x BW collapse: 378->5.5 GB/s); pin hot buffers with zeContextMakeMemoryResident (<=95% totalSize) or annotate // VRAM_RESIDENCY_PIN_OK."})
                if (
                    fp.suffix.lower() in (".cpp", ".hpp", ".h", ".sycl")
                    and re.search(r"cache_hint::uncached", code_ln)
                    and re.search(r"\bxmx::dpas\b", file_txt)
                    and "ESIMD_L3UC_SMALL_M_OK" not in ln
                ):
                    xe_src_traps.append({"code": "ESIMD_L3UC_ON_LARGE_M_REUSE", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "ESIMD L1S_L3UC on XMX GEMM weights is 0% tax at M<=16 (1 M-tile) yet collapses 2.13-2.81x at M>=64 by defeating L3 weight reuse; guard L3UC strictly to M<=16 (annotate // ESIMD_L3UC_SMALL_M_OK) and use L1C_L3C + lsc_prefetch(L1UC_L3C) for M>=64."})
                if (
                    fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c")
                    and re.search(r"\b(?:zeCommandListAppendMemoryCopy|clEnqueueReadBuffer)\s*\([^;]*logits\b", code_ln, re.IGNORECASE)
                    and "LOGITS_D2H_REQUIRED_OK" not in ln
                ):
                    xe_src_traps.append({"code": "OPENCL_LMHEAD_FULL_LOGITS_D2H", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "Copying full [M, V] logits D2H to CPU wastes 1.81-2.64x on large-vocab LM Head (3.192 ms vs 1.763 ms fused W8 or 1.209 ms two-stage W4->W8 at V=245K, M=8); fuse register/SLM argmax/top-K on GPU or annotate // LOGITS_D2H_REQUIRED_OK."})
                if (
                    fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c")
                    and re.search(r"\b(?:std::)?(?:nth_element|partial_sort)\s*\(", code_ln)
                    and re.search(r"\b(?:zeCommandListAppendMemoryCopy|clEnqueueReadBuffer)\b", file_txt)
                    and re.search(r"logits", file_txt, re.IGNORECASE)
                    and "CPU_TOPK_REQUIRED_OK" not in ln
                ):
                    xe_src_traps.append({"code": "OPENCL_TOPK_D2H_CPU_SORT", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "D2H logits copy + CPU nth_element/partial_sort wastes 2.53-12.40 ms/step at V=245K, K=64; move sampling on-GPU via Radix1024+Bitonic512 (0.128-0.151 ms, 16.8-97.2x, 64/64 exact, 0 D2H) or PerWG-512+Bitonic512 (0.064-0.074 ms, 39.5-168.7x), or annotate // CPU_TOPK_REQUIRED_OK."})
                if (
                    fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c")
                    and re.search(r"\bZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP\b", code_ln)
                    and "PROF_TIMESTAMP_OK" not in ln
                ):
                    xe_src_traps.append({"code": "L0_EVENT_POOL_KERNEL_TIMESTAMP", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP adds +45% host launch tax (5.85 vs 4.03 us) on DG2; use zeEventCounterBasedCreate (2.12 us) or zexCommandListAppendWaitOnMemory (0 events) for hot sync, or annotate // PROF_TIMESTAMP_OK."})
                if fp.suffix.lower() in (".cpp", ".hpp", ".h", ".c") and re.search(r"\bzexCommandListAppend(?:WaitOnMemory(?:64)?|WriteToMemory)\s*\(", code_ln):
                    ctx_win = "\n".join(file_lines[max(0, idx - 7) : idx])
                    if not re.search(r"\bZEX_MEM_ACTION_SCOPE_FLAG_HOST\b|1u?\s*<<\s*2\b|ZEX_HOST_SCOPE_OK", ctx_win):
                        xe_src_traps.append({"code": "L0_ZEX_WAIT_MEM_MISSING_HOST_SCOPE", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "zexCommandListAppendWaitOnMemory/WriteToMemory without ZEX_MEM_ACTION_SCOPE_FLAG_HOST (1<<2) skips GPU L3 host-coherence invalidation and exposes stale reads on flags=0u host USM; pass HOST scope or annotate // ZEX_HOST_SCOPE_OK."})
                if (
                    fp.suffix.lower() in (".cl", ".cuh", ".hpp", ".h")
                    and re.search(r"\babs_diff\s*\(", code_ln)
                    and (
                        re.search(r"\bu?char(?:4|8|16)\b", code_ln)
                        or (
                            re.search(r"\bu?char(?:4|8|16)\s+[A-Za-z_]", file_txt)
                            and re.search(r"\bu?char(?:4|8|16)\s+[A-Za-z_0-9]+\s*=\s*abs_diff\s*\(", code_ln)
                        )
                    )
                ):
                    xe_src_traps.append({"code": "OPENCL_ABS_DIFF_UCHAR4_SCALARIZED", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "IGC 26.44 does NOT lower OpenCL abs_diff(uchar4) to hardware sad2: it scalarizes to ~40 instructions (53.15 cyc/SIMD16 = 11.7x slower than native bfe/dp4a); use dp4a or short2 arithmetic instead."})
                if (
                    fp.suffix.lower() in (".cl", ".cuh", ".hpp", ".h")
                    and re.search(r"\btanh\s*\(", code_ln)
                    and "TANH_EXACT_OK" not in ln
                ):
                    xe_src_traps.append({"code": "OPENCL_TANH_SILU_SLOWPATH", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "Xe1 lacks hardware math.tanh: OpenCL tanh() bloats to 890 insts / 56 math.* (7.01x slower than native_exp2 + native_recip for SiLU); use x * native_recip(1 + native_exp2(-x * LOG2E)) or annotate // TANH_EXACT_OK."})
                if (
                    local_slm_vars
                    and not re.search(r"\b__local\b", code_ln)
                    and re.search(r"\b(?:float|half|int|uint|short|ushort|char|uchar|void)[248]?\s*\*\s*[A-Za-z_][A-Za-z0-9_]*\s*=", code_ln)
                ):
                    rhs = code_ln.split("=", 1)[1]
                    if any(re.search(rf"\b{re.escape(lv)}\b", rhs) for lv in local_slm_vars):
                        xe_src_traps.append({"code": "OPENCL_GENERIC_PTR_SLM_STRIP", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "Assigning a __local SLM buffer into a generic pointer forces runtime SLM/UGM address-space branching in IGC 26.44 (145 vs 60 insts = 1.92x slower); keep __local address-space qualifiers explicit."})
                if (
                    fp.suffix.lower() in (".cl", ".cuh", ".hpp", ".h")
                    and re.search(r"\bsub_group_shuffle\s*\([^,]+,[^;]*&\s*(?:15|0x[fF])u?\b", code_ln)
                ):
                    xe_src_traps.append({"code": "OPENCL_SHFL_LUT_INDIRECT_GRF", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "Dynamic 16-entry LUT via SIMD16 sub_group_shuffle(val, idx & 15) emits r[a0.*] indirect GRF indexing on Xe1 (2.26x slower than __constant or SLM LUT: 228 vs 515 Glookup/s); use __constant or SLM LUT."})
                if re.search(r"memory_scope::system|memory_scope_all_svm_devices", ln) and re.search(r"atomic_ref|atomic_load|atomic_fetch_", ln):
                    xe_src_traps.append({"code": "HOST_SYSTEM_ATOMIC_RMW", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "IGC lowers system-scope atomic_load to atomic_or.ugm (PCIe RMW), deadlocking hosts without PCIe AtomicOps; on i915 use volatile+fence, on xe KMD 7.0+ use zero-spin ev_both L0 event handoff."})
                if re.search(r"ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED", ln) or (
                    re.search(r"ze_host_mem_alloc_desc_t", ln) and re.search(r"\b2u?\b", ln) and not re.search(r"\b0u\b|\b1u\b|\b4u\b", ln)
                ):
                    xe_src_traps.append({"code": "HOST_USM_2U_BIAS_UNCACHED", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "On DG2 + xe KMD 7.0 + L0 26.44, touching host USM flags=2u (BIAS_UNCACHED, often mislabeled WC — WC is 4u) even read-only stickily poisons CCS0 11-32x; use flags=0u + ev_both L0 events."})
                if re.search(r"UR_L0_USE_IMMEDIATE_COMMANDLISTS\s*=\s*0\b|setenv\s*\(\s*\"UR_L0_USE_IMMEDIATE_COMMANDLISTS\"\s*,\s*\"0\"", ln):
                    xe_src_traps.append({"code": "UR_L0_IMM_CL_DISABLED", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "Disabling UR_L0_USE_IMMEDIATE_COMMANDLISTS triggers 80K+ zeCommandListAppendEventReset ops (77-89 ms GPU + >500 ms host overhead); keep immediate command lists enabled (=1)."})
                if re.search(r"\b(ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING|CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE)\b", ln):
                    xe_src_traps.append({"code": "UNORDERED_CL_HAZARD", "file": rel, "line": idx, "snippet": ln.strip()[:140], "advice": "On DG2 + L0 26.44, unordered CCS0 command lists yield 0% inter-launch compute/copy overlap and can break speculative drafter dependencies (96% -> 1.5%); keep in-order CLs and use intra-kernel fused_eu_h2d."})
                if (
                    re.search(r"\bstatic\b", code_ln)
                    and not re.search(r"\b(?:const|constexpr|thread_local|_Thread_local)\b", code_ln)
                ):
                    if re.search(r"\b(cl_mem|sycl::buffer|zeMemAllocHost|zeMemAllocDevice|malloc_host|malloc_device)\b", code_ln):
                        flagged_static_lines.add(idx)
                        xe_src_traps.append({
                            "code": "STATIC_SHARED_USM_HANDLE",
                            "file": rel,
                            "line": idx,
                            "snippet": ln.strip()[:140],
                            "advice": "Mutable static USM/OpenCL buffer handle shared across concurrent queues clobbers up to 99% of async checks (invisible to L0 validation layers); allocate per-stream/per-context owned slots.",
                        })
                    else:
                        m_sp = re.search(r"\bstatic\b[^=;]*\*\s*([A-Za-z_][A-Za-z0-9_]*)", code_ln)
                        if m_sp:
                            static_ptrs[m_sp.group(1)] = (idx, ln.strip()[:140])
                elif static_ptrs and re.search(r"\b(zeMemAllocHost|zeMemAllocDevice|malloc_host|malloc_device|clCreateBuffer)\b", code_ln):
                    for pname, (pline, psnip) in list(static_ptrs.items()):
                        if pline not in flagged_static_lines and re.search(rf"\b{re.escape(pname)}\b", code_ln):
                            flagged_static_lines.add(pline)
                            xe_src_traps.append({
                                "code": "STATIC_SHARED_USM_HANDLE",
                                "file": rel,
                                "line": pline,
                                "snippet": psnip,
                                "advice": "Mutable static USM pointer populated by GPU/host USM allocator clobbers concurrent queues (99% clobber rate under short-lock async enqueue); use per-stream owned slots.",
                            })
                if (
                    not has_cw_2pi
                    and re.search(r"\bnative_(?:sin|cos)\s*\([^)]*\b(?:theta|angle|freq|pos|rope)\b", code_ln, re.IGNORECASE)
                ):
                    xe_src_traps.append({
                        "code": "ROPE_UNREDUCED_NATIVE_TRIG",
                        "file": rel,
                        "line": idx,
                        "snippet": ln.strip()[:140],
                        "advice": "DG2 native_sin/native_cos collapses to 0.350 error at 1e6 rad (and diverges from compile-time literal folding); wrap RoPE angles with 3-limb FP32 Cody-Waite 2*pi reduction (3.48e-8 err, 2.87x faster than IEEE sin/cos).",
                    })
            if fp.suffix.lower() in (".cl", ".cuh", ".hpp", ".h"):
                full_txt = file_txt
                if "intel_work_group_barrier_arrive" in full_txt:
                    # Detect early return/continue before intel_work_group_barrier_arrive inside __kernel functions (IGC 26.44 miscompile/hang)
                    for km in re.finditer(r"__kernel\b[^{]*\{", full_txt):
                        k_start = km.end()
                        bar_pos = full_txt.find("intel_work_group_barrier_arrive", k_start)
                        if bar_pos == -1:
                            continue
                        next_k = full_txt.find("__kernel", k_start)
                        if next_k != -1 and next_k < bar_pos:
                            continue
                        pre_bar = full_txt[k_start:bar_pos]
                        for m_ret in re.finditer(r"\b(return|continue)\s*;", pre_bar):
                            ctx_line = pre_bar[max(0, m_ret.start() - 100) : m_ret.end() + 20]
                            # Skip whole-grid uniform zero-work guards (e.g. `if (iters <= 0) return;` before any loop),
                            # while still catching every `continue;` and any WG/lane-divergent `return;` (get_group_id/gid/lid).
                            if m_ret.group(1) == "return" and re.search(
                                r"if\s*\(\s*(?:iters|n_tiles|n|count)\s*<=?\s*0\s*\)\s*return\s*;",
                                ctx_line,
                            ):
                                continue
                            line_no = full_txt[: k_start + m_ret.start()].count("\n") + 1
                            xe_src_traps.append({
                                "code": "SPLIT_BARRIER_EARLY_RETURN",
                                "file": rel,
                                "line": line_no,
                                "snippet": pre_bar[max(0, m_ret.start() - 40) : m_ret.end() + 20].strip().replace("\n", " ")[:140],
                                "advice": "IGC 26.44 miscompiles return/continue before intel_work_group_barrier_arrive/wait (silent 1M-9.6M float corruption or GPU hang RC=124); size persistent grids from the host and keep early returns strictly in regular barrier() kernels.",
                            })
                            break
                if "_matrix_mad_" in full_txt:
                    k_matches = list(re.finditer(r"__kernel\b[^{]*\{", full_txt))
                    for ki, km in enumerate(k_matches):
                        k_start = km.end()
                        k_end = k_matches[ki + 1].start() if (ki + 1 < len(k_matches)) else len(full_txt)
                        k_body = full_txt[k_start:k_end]
                        m_mm = re.search(
                            r"intel_sub_group_([a-z0-9]+)_([a-z0-9]+)_(split_)?matrix_mad_k(\d+)[a-z0-9_]*\s*\(\s*([^,]+),\s*([^,]+),\s*([^)]+)\)",
                            k_body,
                        )
                        if not m_mm:
                            continue
                        pre_attr = full_txt[max(0, km.start() - 200) : km.start()]
                        m_sg = re.search(r"intel_reqd_sub_group_size\s*\(\s*(8|16)\s*\)", pre_attr)
                        line_no = full_txt[: k_start + m_mm.start()].count("\n") + 1
                        snip = k_body[m_mm.start() : min(len(k_body), m_mm.end() + 40)].strip().replace("\n", " ")[:140]
                        if not m_sg:
                            xe_src_traps.append({
                                "code": "OPENCL_XMX_MISSING_REQD_SG",
                                "file": rel,
                                "line": line_no,
                                "snippet": snip,
                                "advice": "OpenCL XMX kernel omits __attribute__((intel_reqd_sub_group_size(8))) (Xe1) or (16) (Xe2); IGC defaults to SIMD16/32 and breaks subgroup lane indexing.",
                            })
                            continue
                        reqd_sg = int(m_sg.group(1))
                        a_dt, b_dt, is_split, k_depth_s, a_expr, acc_expr = (
                            m_mm.group(1).lower(),
                            m_mm.group(2).lower(),
                            bool(m_mm.group(3)),
                            m_mm.group(4),
                            m_mm.group(5).strip(),
                            m_mm.group(7).strip(),
                        )
                        if a_dt in ("i8", "u8", "i4", "u4", "i2", "u2") or b_dt in ("i8", "u8", "i4", "u4", "i2", "u2"):
                            is_uint_acc = bool(re.match(r"^as_uint[248]?\b", acc_expr))
                            if not is_uint_acc:
                                m_acc = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)$", acc_expr)
                                if m_acc:
                                    av = re.escape(m_acc.group(1))
                                    is_uint_acc = bool(
                                        re.search(rf"\buint[248]?\s+(?:[^;=,]+(?:=\s*[^,;]+)?\s*,\s*)*{av}\b", k_body)
                                    )
                            if is_uint_acc:
                                xe_src_traps.append({
                                    "code": "OPENCL_XMX_UNSIGNED_ACC_TYPE",
                                    "file": rel,
                                    "line": line_no,
                                    "snippet": snip,
                                    "advice": f"OpenCL XMX `{a_dt}_{b_dt}_k{k_depth_s}` requires signed `int*` accumulator even for unsigned operands (`u8_u8`/`u4_u4`/`u2_u2`); passing `uint*` fails OpenCL overload resolution.",
                                })
                        if reqd_sg == 8 and (a_dt in ("tf32", "bf8", "hf8", "e4m3", "e5m2", "e2m1") or b_dt in ("tf32", "bf8", "hf8", "e4m3", "e5m2", "e2m1")):
                            xe_src_traps.append({
                                "code": "OPENCL_XMX_UNSUPPORTED_ARCH_OP",
                                "file": rel,
                                "line": line_no,
                                "snippet": snip,
                                "advice": f"OpenCL XMX `{a_dt}_{b_dt}` requires Xe2/Xe3 SIMD16 (ExecutionSize=16) and is unsupported on Xe1 DG2 SIMD8 (acm-g10); guard behind Xe2 SIMD16 or use f16/bf16/i8/i4/i2 on Xe1.",
                            })
                            continue
                        if reqd_sg == 16 and is_split:
                            xe_src_traps.append({
                                "code": "OPENCL_XMX_UNSUPPORTED_ARCH_OP",
                                "file": rel,
                                "line": line_no,
                                "snippet": snip,
                                "advice": "OpenCL `split_matrix_mad` (dpasw) is Xe1 SIMD8 only and removed on Xe2 SIMD16 (bmg-g21); switch to standard `matrix_mad` (dpas) on Xe2.",
                            })
                            continue
                        _a_elem_bits = {
                            "tf32": 32, "f16": 16, "bf16": 16,
                            "i8": 8, "u8": 8, "bf8": 8, "hf8": 8, "e4m3": 8, "e5m2": 8,
                            "i4": 4, "u4": 4, "e2m1": 4, "i2": 2, "u2": 2,
                        }
                        a_bits = _a_elem_bits.get(a_dt)
                        k_depth = int(k_depth_s)
                        # TF32 has no 16-bit OpenCL scalar type; on Xe2 SIMD16 it passes 32-bit float/float2/float4 (half vector len).
                        expected_lane_bits = 32 if a_dt == "tf32" else ((a_bits * k_depth) // reqd_sg if a_bits else 0)
                        actual_lane_bits = 0
                        if re.match(r"^as_(?:u?int|float)[248]?\b", a_expr):
                            actual_lane_bits = 32
                        elif re.match(r"^as_u?short[248]?\b", a_expr):
                            actual_lane_bits = 16
                        elif re.match(r"^as_u?char[248]?\b", a_expr):
                            actual_lane_bits = 8
                        else:
                            m_var = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)$", a_expr)
                            if m_var:
                                vname = re.escape(m_var.group(1))
                                if re.search(rf"\b(?:u?int|float)[248]?\s+{vname}\b", k_body):
                                    actual_lane_bits = 32
                                elif re.search(rf"\bu?short[248]?\s+{vname}\b", k_body):
                                    actual_lane_bits = 16
                                elif re.search(rf"\bu?char[248]?\s+{vname}\b", k_body):
                                    actual_lane_bits = 8
                        if expected_lane_bits in (8, 16, 32) and actual_lane_bits in (8, 16, 32) and actual_lane_bits != expected_lane_bits:
                            exp_name = {32: "(u)int*/float*", 16: "(u)short*", 8: "(u)char*"}[expected_lane_bits]
                            act_name = {32: "(u)int*/float*", 16: "(u)short*", 8: "(u)char*"}[actual_lane_bits]
                            xe_src_traps.append({
                                "code": "OPENCL_XMX_A_TYPE_MISMATCH",
                                "file": rel,
                                "line": line_no,
                                "snippet": snip,
                                "advice": f"OpenCL XMX `{a_dt}_{b_dt}_k{k_depth}` at SIMD{reqd_sg} requires {exp_name} A-operand ((a_bits*K)/sg={expected_lane_bits} b/lane), but got {act_name}; mismatched width can compile cleanly yet silently emit dpas=0.",
                            })

    hard_fail = bool(spills or source_ban_hits or dg2_block2d_errors)
    warn_fail = bool(
        private_mem_warns or fp64_warns or smem_bw_warns or slm_d16_warns
        or xmx_d32x8t_warns or store_ugm_wt_uc_warns or fence_ugm_evict_warns
        or ieee_div_warns or indirect_grf_warns or low_rcount_dpas_warns or xmx_scalar_slm_warns or dpas_spill_try_dpasw_warns or dummy_dpas_bloat_warns or asymmetric_wide_a_dpas_warns or xmx_sfu_clash_warns or dpas_int_scale_mach_warns or atomic_cas_warns or scalar_ugm_warns or slm_pow2_cliff_warns
        or sfu_warns or usm_shared_hits or host_polling_loops
        or int32_mul_warns or dp4a_trap_warns or swsb_stall_warns or xe_src_traps
    )
    xe_isa_sum = {
        "kernel_count": len(isa_kernels),
        "dpas_kernels": sum(1 for k in isa_kernels if (k.get("dpas") or 0) > 0),
        "dpasw_kernels": sum(1 for k in isa_kernels if (k.get("dpasw") or 0) > 0),
        "dpas_int4_kernels": sum(1 for k in isa_kernels if (k.get("dpas_int4") or 0) > 0),
        "dpas_int8_kernels": sum(1 for k in isa_kernels if (k.get("dpas_int8") or 0) > 0),
        "dp4a_kernels": sum(1 for k in isa_kernels if (k.get("dp4a") or 0) > 0),
        "dp4a_without_dpas_kernels": len(dp4a_trap_warns),
        "int32_mul_emul_kernels": len(int32_mul_warns),
        "int32_mul_emul_kernels_all": sum(1 for k in isa_kernels if (k.get("int32_mul_emul_ops") or 0) > 0),
        "total_mach_ops": sum(int(k.get("int32_mul_emul_ops") or 0) for k in isa_kernels),
        "swsb_stall_kernels": len(swsb_stall_warns),
        "spill_kernels": len(spills),
        "dg2_block2d_hang_kernels": len(dg2_block2d_errors),
        "private_mem_kernels": len(private_mem_warns),
        "slm_byte_wide_kernels": len(smem_bw_warns),
        "slm_d16_kernels": len(slm_d16_warns),
        "xmx_slm_d32x8t_kernels": len(xmx_d32x8t_warns),
        "store_ugm_wt_uc_kernels": len(store_ugm_wt_uc_warns),
        "fence_ugm_evict_kernels": len(fence_ugm_evict_warns),
        "ieee_div_slowpath_kernels": len(ieee_div_warns),
        "indirect_grf_array_kernels": len(indirect_grf_warns),
        "low_rcount_dpas_kernels": len(low_rcount_dpas_warns),
        "xmx_scalar_slm_kernels": len(xmx_scalar_slm_warns),
        "dpas_spill_try_dpasw_kernels": len(dpas_spill_try_dpasw_warns),
        "dummy_dpas_bloat_kernels": len(dummy_dpas_bloat_warns),
        "asymmetric_wide_a_dpas_kernels": len(asymmetric_wide_a_dpas_warns),
        "xmx_sfu_clash_kernels": len(xmx_sfu_clash_warns),
        "dpas_int_scale_mach_kernels": len(dpas_int_scale_mach_warns),
        "atomic_cas_kernels": len(atomic_cas_warns),
        "scalar_ugm_byte_d16_kernels": len(scalar_ugm_warns),
        "slm_pow2_cliff_kernels": len(slm_pow2_cliff_warns),
        "sfu_mufu_kernels": len(sfu_warns),
    }
    res: dict[str, Any] = {
        "kind": "xe_audit",
        "backend": "intel_xe",
        "binary": used_dir,
        "passed": not hard_fail,
        "has_warnings": warn_fail,
        "summary": {
            "passed": not hard_fail,
            "has_warnings": warn_fail,
            "kernels": len(isa_kernels),
            "spills": len(spills),
            "dg2_block2d_hang": len(dg2_block2d_errors),
            "private_mem_kernels": len(private_mem_warns),
            "dpas_kernels": xe_isa_sum["dpas_kernels"],
            "dpasw_kernels": xe_isa_sum["dpasw_kernels"],
            "dpas_int8_kernels": xe_isa_sum["dpas_int8_kernels"],
            "dpas_int4_kernels": xe_isa_sum["dpas_int4_kernels"],
            "dp4a_without_dpas": len(dp4a_trap_warns),
            "int32_mul_emul": len(int32_mul_warns),
            "int32_mul_emul_all": xe_isa_sum["int32_mul_emul_kernels_all"],
            "slm_byte_wide": len(smem_bw_warns),
            "slm_d16": len(slm_d16_warns),
            "xmx_slm_d32x8t": len(xmx_d32x8t_warns),
            "store_ugm_wt_uc": len(store_ugm_wt_uc_warns),
            "fence_ugm_evict": len(fence_ugm_evict_warns),
            "ieee_div_slowpath": len(ieee_div_warns),
            "indirect_grf_array": len(indirect_grf_warns),
            "low_rcount_dpas": len(low_rcount_dpas_warns),
            "xmx_scalar_slm": len(xmx_scalar_slm_warns),
            "dpas_spill_try_dpasw": len(dpas_spill_try_dpasw_warns),
            "dummy_dpas_bloat": len(dummy_dpas_bloat_warns),
            "asymmetric_wide_a_dpas": len(asymmetric_wide_a_dpas_warns),
            "xmx_sfu_clash": len(xmx_sfu_clash_warns),
            "dpas_int_scale_mach": len(dpas_int_scale_mach_warns),
            "atomic_cas": len(atomic_cas_warns),
            "scalar_ugm_byte_d16": len(scalar_ugm_warns),
            "slm_pow2_cliff": len(slm_pow2_cliff_warns),
            "sfu_mufu": len(sfu_warns),
            "swsb_stall": len(swsb_stall_warns),
            "fp64": len(fp64_warns),
            "usm_shared": len(usm_shared_hits),
            "source_traps": len(xe_src_traps),
            "source_ban_hits": len(source_ban_hits),
        },
        "spills": spills,
        "binary_spills": spills,
        "source_ban_hits": source_ban_hits,
        "source_fp_buffers": [],
        "host_polling_loops": host_polling_loops,
        "dead_global_kernels": [],
        "accidental_fp64_warnings": fp64_warns,
        "smem_byte_wide_warnings": smem_bw_warns,
        "mufu_offload_warnings": sfu_warns,
        "divergent_ldc_warnings": [],
        "half_zero_imma_k32_warnings": [],
        "xe_private_mem_warnings": private_mem_warns[:30],
        "xe_dg2_block2d_errors": dg2_block2d_errors[:30],
        "xe_slm_d16_warnings": slm_d16_warns[:30],
        "xe_xmx_d32x8t_slm_warnings": xmx_d32x8t_warns[:30],
        "xe_store_ugm_wt_uc_warnings": store_ugm_wt_uc_warns[:30],
        "xe_fence_ugm_evict_warnings": fence_ugm_evict_warns[:30],
        "xe_ieee_div_slowpath_warnings": ieee_div_warns[:30],
        "xe_indirect_grf_warnings": indirect_grf_warns[:30],
        "xe_low_rcount_dpas_warnings": low_rcount_dpas_warns[:30],
        "xe_xmx_scalar_slm_warnings": xmx_scalar_slm_warns[:30],
        "xe_dpas_spill_try_dpasw_warnings": dpas_spill_try_dpasw_warns[:30],
        "xe_dummy_dpas_bloat_warnings": dummy_dpas_bloat_warns[:30],
        "xe_asymmetric_wide_a_dpas_warnings": asymmetric_wide_a_dpas_warns[:30],
        "xe_xmx_sfu_clash_warnings": xmx_sfu_clash_warns[:30],
        "xe_dpas_int_scale_mach_warnings": dpas_int_scale_mach_warns[:30],
        "xe_atomic_cas_warnings": atomic_cas_warns[:30],
        "xe_scalar_ugm_warnings": scalar_ugm_warns[:30],
        "xe_slm_pow2_cliff_warnings": slm_pow2_cliff_warns[:30],
        "xe_usm_shared_warnings": usm_shared_hits[:30],
        "xe_fp64_source_warnings": fp64_src_hits[:30],
        "xe_int32_mul_emul_warnings": int32_mul_warns[:30],
        "xe_dp4a_without_dpas_warnings": dp4a_trap_warns[:30],
        "xe_swsb_stall_warnings": swsb_stall_warns[:30],
        "xe_coissue_opportunities": coissue_hints[:30],
        "xe_source_traps": xe_src_traps[:30],
        "xe_isa_summary": xe_isa_sum,
        "warnings": [],
    }
    if json_out:
        atomic_write_json(json_out, res)
    return res


def _compile_and_audit_xe_rung(
    arch: str,
    target_file: Path,
    tdir: Path,
    *,
    ext: str,
    ocloc: str | None,
    icpx: str | None,
    extra_opts: list[str] | None,
    timeout_secs: int,
    max_grf: int | None,
    wg_threads: int,
    allow_private_mem: bool,
    allow_indirect_grf: bool,
) -> dict[str, Any]:
    caps = get_xe_arch_caps(arch)
    out_dir = tdir / arch.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out_bin: Path | None = None
    if ext in (".cl", ".spv"):
        if not ocloc:
            raise RuntimeError("`ocloc` not found. Install `intel-ocloc`.")
        cmd = [ocloc, "compile", "-device", arch, "-file", str(target_file), "-output_no_suffix", "-out_dir", str(out_dir)]
        if ext == ".spv":
            cmd.append("-spirv_input")
        if extra_opts:
            cmd.extend(["-options", " ".join(extra_opts)])
    else:
        if not icpx:
            raise RuntimeError("`icpx` not found. Source `/opt/intel/oneapi/setvars.sh`.")
        out_bin = out_dir / "a.so"
        cmd = [
            icpx, "-fsycl", "-O2", "-shared", "-fPIC", str(target_file),
            "-fsycl-targets=spir64_gen",
            "-Xsycl-target-backend", f"-device {arch}",
            *(extra_opts or []),
            "-o", str(out_bin),
        ]
    res = run_cmd(cmd, timeout=timeout_secs)
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    retry_mgr = bool(re.search(r"RetryManager.*recompilation", combined, re.IGNORECASE))
    fp64_err = bool(
        re.search(r"double type is not supported|fp64.*not supported|cl_khr_fp64", combined, re.IGNORECASE)
        and res.returncode != 0
    )

    isa_kernels: list[dict[str, Any]] = []
    if res.returncode == 0 and ocloc:
        if ext in (".cl", ".spv"):
            bins = sorted(out_dir.glob("*.bin"))
            for b_idx, bf in enumerate(bins):
                ddir = out_dir / f"disasm_{b_idx}"
                ddir.mkdir(exist_ok=True)
                _disasm_with_ocloc(ocloc, bf, ddir, preferred_arch=arch)
                isa_kernels.extend(_collect_asm_dir(ddir, "ocloc_disasm"))
        elif out_bin is not None and out_bin.is_file():
            isa_kernels.extend(_extract_aot_zebins_from_elf(out_bin, ocloc, preferred_arch=arch))

    ze_spill_bytes = 0
    ze_private_bytes = 0
    asm_spill_ops = 0
    indirect_grf_ops = 0
    dg2_block2d_ops = 0
    dpas_ops = 0
    dpasw_ops = 0
    dp4a_ops = 0
    fp64_ops = 0
    spilled_kernels: list[str] = []
    private_kernels: list[str] = []
    indirect_grf_kernels: list[str] = []
    grf_cliff_kernels: list[str] = []
    slm_cliff_kernels: list[str] = []
    max_grf_seen = 0
    min_occ_pct: float | None = None
    kernel_rows: list[dict[str, Any]] = []

    for k in isa_kernels:
        kn = k.get("display_name") or k["kernel"]
        sb = int(k.get("spill_mem_bytes") or 0)
        pb = int(k.get("private_mem_bytes") or 0)
        a_sp = int(k.get("asm_spill_ops") or 0)
        ig = int(k.get("indirect_grf_ops") or 0)
        b2d = int(k.get("block2d_ops") or 0)
        grf = int(k.get("grf") or caps["default_grf"])
        simd = int(k.get("simd") or caps["native_simd"])
        slm = int(k.get("slm_bytes") or 0)
        occ = estimate_xe_occupancy(
            arch,
            grf,
            simd,
            slm,
            wg_threads=wg_threads,
            eu_thread_count=k.get("eu_thread_count"),
        )
        ze_spill_bytes += sb
        ze_private_bytes += pb
        asm_spill_ops += a_sp
        indirect_grf_ops += ig
        dpas_ops += int(k.get("dpas") or 0)
        dpasw_ops += int(k.get("dpasw") or 0)
        dp4a_ops += int(k.get("dp4a") or 0)
        fp64_ops += int(k.get("fp64_ops") or 0)
        if not caps["has_block2d"]:
            dg2_block2d_ops += b2d
        max_grf_seen = max(max_grf_seen, grf)
        min_occ_pct = occ["occ_pct"] if min_occ_pct is None else min(min_occ_pct, occ["occ_pct"])
        if sb > 0 or a_sp > 0:
            spilled_kernels.append(f"{kn}:{sb}B/{a_sp}op")
        if pb > 0:
            private_kernels.append(f"{kn}:{pb}B")
        if ig > 0:
            indirect_grf_kernels.append(f"{kn}:{ig}op")
        if occ["grf_cliff"]:
            grf_cliff_kernels.append(f"{kn}:{grf}g/{occ['threads_per_xve']}t")
        if occ["slm_cliff"]:
            slm_cliff_kernels.append(f"{kn}:{slm}B->{occ['slm_allocated_bytes']}B")
        kernel_rows.append({
            "kernel": k["kernel"],
            "display_name": kn,
            "simd": simd,
            "grf": grf,
            "eu_thread_count": occ["threads_per_xve"],
            "max_threads_per_xve": occ["max_threads_per_xve"],
            "wgs_per_xc": occ["wgs_per_xc"],
            "occ_pct": occ["occ_pct"],
            "limiting_factor": occ["limiting_factor"],
            "grf_cliff": occ["grf_cliff"],
            "slm_bytes": slm,
            "slm_allocated_bytes": occ["slm_allocated_bytes"],
            "slm_cliff": occ["slm_cliff"],
            "spill_mem_bytes": sb,
            "asm_spill_ops": a_sp,
            "spill_stores": int(k.get("spill_stores") or 0),
            "spill_loads": int(k.get("spill_loads") or 0),
            "private_mem_bytes": pb,
            "indirect_grf_ops": ig,
            "dpas": int(k.get("dpas") or 0),
            "dpasw": int(k.get("dpasw") or 0),
            "dp4a": int(k.get("dp4a") or 0),
            "block2d_ops": b2d,
            "fp64_ops": int(k.get("fp64_ops") or 0),
            "instructions": int(k.get("instructions") or 0),
        })

    fail_reasons: list[str] = []
    if res.returncode != 0:
        fail_reasons.append("COMPILE_FAIL")
    elif not kernel_rows:
        fail_reasons.append("ZERO_KERNELS")
    if ze_spill_bytes > 0 or asm_spill_ops > 0:
        fail_reasons.append("SPILL")
    if ze_private_bytes > 0 and not allow_private_mem:
        fail_reasons.append("PRIVATE_MEM")
    if indirect_grf_ops > 0 and not allow_indirect_grf:
        fail_reasons.append("INDIRECT_GRF")
    if dg2_block2d_ops > 0:
        fail_reasons.append("DG2_BLOCK2D_HANG")
    if max_grf is not None and max_grf_seen > max_grf:
        fail_reasons.append(f"MAX_GRF_EXCEEDED({max_grf_seen}>{max_grf})")

    spill_count = len(spilled_kernels)
    ok = len(fail_reasons) == 0
    return {
        "arch": caps["arch"],
        "family": caps["family"],
        "form_factor": caps["form_factor"],
        "grf_bytes": int(caps["grf_bytes"]),
        "xmx_lanes": int(caps["xmx_lanes"]),
        "has_vrt": bool(caps["has_vrt"]),
        "ok": ok,
        "fail_reasons": fail_reasons,
        "returncode": res.returncode,
        "elapsed_ms": ms,
        "kernel_count": len(kernel_rows),
        "spills_mentioned": spill_count,
        "asm_spill_ops": asm_spill_ops,
        "retry_manager_recompiled": retry_mgr,
        "ze_spill_bytes": ze_spill_bytes,
        "ze_private_bytes": ze_private_bytes,
        "indirect_grf_ops": indirect_grf_ops,
        "dg2_block2d_ops": dg2_block2d_ops,
        "dpas_ops": dpas_ops,
        "dpasw_ops": dpasw_ops,
        "dp4a_ops": dp4a_ops,
        "fp64_ops": fp64_ops,
        "max_grf": max_grf_seen,
        "min_occ_pct": min_occ_pct if min_occ_pct is not None else 0.0,
        "spilled_kernels": spilled_kernels[:15],
        "private_kernels": private_kernels[:15],
        "indirect_grf_kernels": indirect_grf_kernels[:15],
        "grf_cliff_kernels": grf_cliff_kernels[:15],
        "slm_cliff_kernels": slm_cliff_kernels[:15],
        "fp64_unsupported": fp64_err,
        "kernels": kernel_rows[:40],
        "tail": combined.strip()[-400:],
    }


def xe_ocloc_matrix(
    target_file: Path,
    *,
    archs: str | list[str] | tuple[str, ...] | None = None,
    extra_opts: list[str] | None = None,
    json_out: Path | None = None,
    timeout_secs: int = 180,
    max_grf: int | None = None,
    wg_threads: int = 256,
    allow_private_mem: bool = False,
    allow_indirect_grf: bool = False,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Cross-arch Intel Xe AOT compilation + ISA/spill/GRF/occupancy matrix (full parity with `ptxas-matrix`)."""
    if not target_file.is_file():
        raise RuntimeError(f"Target source/SPIR-V file not found: `{target_file}`")
    ocloc = _find_bin("ocloc")
    icpx = _find_bin("icpx")
    rungs = resolve_xe_rungs(archs)
    ext = target_file.suffix.lower()
    if ext in (".cl", ".spv") and not ocloc:
        raise RuntimeError("`ocloc` not found. Install `intel-ocloc`.")
    if ext not in (".cl", ".spv") and not icpx:
        raise RuntimeError("`icpx` not found. Source `/opt/intel/oneapi/setvars.sh`.")

    max_workers = max(1, min(int(jobs or 4), len(rungs)))
    rows_by_arch: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="xe_ocloc_mat_") as td:
        tdir = Path(td)
        if max_workers == 1:
            for arch in rungs:
                rows_by_arch[arch] = _compile_and_audit_xe_rung(
                    arch,
                    target_file,
                    tdir,
                    ext=ext,
                    ocloc=ocloc,
                    icpx=icpx,
                    extra_opts=extra_opts,
                    timeout_secs=timeout_secs,
                    max_grf=max_grf,
                    wg_threads=wg_threads,
                    allow_private_mem=allow_private_mem,
                    allow_indirect_grf=allow_indirect_grf,
                )
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    arch: pool.submit(
                        _compile_and_audit_xe_rung,
                        arch,
                        target_file,
                        tdir,
                        ext=ext,
                        ocloc=ocloc,
                        icpx=icpx,
                        extra_opts=extra_opts,
                        timeout_secs=timeout_secs,
                        max_grf=max_grf,
                        wg_threads=wg_threads,
                        allow_private_mem=allow_private_mem,
                        allow_indirect_grf=allow_indirect_grf,
                    )
                    for arch in rungs
                }
                for arch in rungs:
                    rows_by_arch[arch] = futs[arch].result()

    rows = [rows_by_arch[a] for a in rungs]
    all_ok = all(r["ok"] for r in rows)

    # Cross-rung divergence diagnostics (critical for codegen tile selection across 32B Xe1 vs 64B Xe2/Xe3).
    divergence: list[str] = []
    xe1_spills = [r["arch"] for r in rows if r["grf_bytes"] == 32 and (r["ze_spill_bytes"] > 0 or r["asm_spill_ops"] > 0)]
    xe23_clean = [r["arch"] for r in rows if r["grf_bytes"] == 64 and r["returncode"] == 0 and r["ze_spill_bytes"] == 0 and r["asm_spill_ops"] == 0]
    if xe1_spills and xe23_clean:
        divergence.append(
            f"32B_GRF_SPILL_ON_XE1_ONLY: spills on {', '.join(xe1_spills)} (32B GRF) while clean on {', '.join(xe23_clean)} (64B GRF) — split tile size or use dpasw for Xe1 rung."
        )
    has_xmx_rungs = [r["arch"] for r in rows if r["dpas_ops"] > 0]
    no_xmx_fails = [r["arch"] for r in rows if r["xmx_lanes"] == 0 and r["returncode"] != 0]
    if has_xmx_rungs and no_xmx_fails:
        divergence.append(
            f"NO_XMX_IGPU_BUILD_FAIL: uses DPAS on {', '.join(has_xmx_rungs)} but fails on non-XMX iGPU {', '.join(no_xmx_fails)} (Xe-LPG) — add SIMD16 DP4a fallback rung."
        )
    grf_cliff_rungs = [r["arch"] for r in rows if r["grf_cliff_kernels"]]
    if grf_cliff_rungs:
        divergence.append(
            f"GRF_OCCUPANCY_CLIFF: reduced threads/XVE on {', '.join(grf_cliff_rungs)} (check grf_cliff_kernels)."
        )

    report = {
        "kind": "xe_ocloc_matrix",
        "target": str(target_file),
        "passed": all_ok,
        "summary": {
            "rungs": len(rows),
            "passed_rungs": sum(1 for r in rows if r["ok"]),
            "failed_rungs": [r["arch"] for r in rows if not r["ok"]],
            "spill_rungs": [r["arch"] for r in rows if r["ze_spill_bytes"] > 0 or r["asm_spill_ops"] > 0],
            "private_mem_rungs": [r["arch"] for r in rows if r["ze_private_bytes"] > 0],
            "indirect_grf_rungs": [r["arch"] for r in rows if r["indirect_grf_ops"] > 0],
            "max_grf_seen": max((r["max_grf"] for r in rows), default=0),
            "worst_occ_pct": min((r["min_occ_pct"] for r in rows if r["kernel_count"] > 0), default=0.0),
            "divergence": divergence,
        },
        "archs": rows,
    }
    if json_out:
        atomic_write_json(json_out, report)
    return report


def xe_sanitize(
    cmd_argv: list[str],
    *,
    backend: str = "auto",
    timeout_secs: int = 180,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run target with Intel Level Zero / Unified Runtime / Vulkan validation layers enabled (parity with `sanitize`)."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `xe-sanitize`.")
    env = dict(os.environ)
    enabled_layers: list[str] = []
    if backend in ("auto", "sycl", "l0"):
        env["ZE_ENABLE_VALIDATION_LAYER"] = "1"
        env["ZE_ENABLE_PARAMETER_VALIDATION"] = "1"
        env["UR_L0_DEBUG"] = "1"
        enabled_layers.extend(["ZE_VALIDATION_LAYER", "ZE_PARAMETER_VALIDATION", "UR_L0_DEBUG"])
    if backend in ("auto", "vulkan"):
        vk_layer_json = Path("/usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json")
        if vk_layer_json.is_file():
            env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
            enabled_layers.append("VK_LAYER_KHRONOS_validation")

    t0 = time.monotonic()
    p = subprocess.run(cmd_argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_secs, check=False)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    out = p.stdout or ""
    err_pat = re.compile(
        r"(ZE_RESULT_ERROR_[A-Z0-9_]+|VUID-[^\s:]+|Validation Error:|UR_RESULT_ERROR_[A-Z0-9_]+|SIGSEGV|device lost|out of memory|Engine reset|Timedout job|CAT error|devcoredump)",
        re.IGNORECASE,
    )
    errors = []
    for ln in out.splitlines():
        if err_pat.search(ln):
            errors.append(ln.strip()[:220])
    passed = (p.returncode == 0) and (len(errors) == 0)
    report = {
        "kind": "xe_sanitize",
        "passed": passed,
        "returncode": p.returncode,
        "wall_ms": wall_ms,
        "enabled_layers": enabled_layers,
        "error_count": len(errors),
        "errors": errors[:40],
        "output_tail": out.strip()[-1500:],
    }
    if json_out:
        atomic_write_json(json_out, report)
    return report

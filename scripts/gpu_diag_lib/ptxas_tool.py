"""Cross-rung CUDA compilation & `ptxas -v` + SASS spill/trampoline matrix (`sm_61`..`sm_121a`)."""
from __future__ import annotations

import contextlib
import functools
import re
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

from .common import (
    CUDA_LEGACY_IMAGE_DEFAULT,
    CUDA_MODERN_IMAGE_DEFAULT,
    find_nvidia_bin_optional,
    get_work_tmp_root,
    run_cmd,
)
from .docker_tool import DockerExecSession, acquire_docker_session, run_in_docker_session

DEFAULT_RUNGS = ["sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"]
LEGACY_RUNGS = {"sm_50", "sm_52", "sm_53", "sm_60", "sm_61", "sm_62", "sm_70", "sm_72"}

# Per-SM hardware limits:
#   (max_regs_per_sm, max_warps_per_sm, max_ctas_per_sm, max_smem_bytes, reserved_smem_bytes, smem_align_bytes, max_barriers_per_sm, max_smem_per_block)
# Verified verbatim against CUDA 13.5 `/opt/cuda/include/cuda_occupancy.h` & live `sm_89` silicon.
_SM_HW_CAPS: dict[str, tuple[int, int, int, int, int, int, int, int]] = {
    "sm_61": (65536, 64, 32, 98304, 0, 256, 64, 49152),
    "sm_70": (65536, 64, 32, 98304, 0, 256, 64, 98304),
    "sm_75": (65536, 32, 16, 65536, 0, 256, 32, 65536),
    "sm_80": (65536, 64, 32, 167936, 1024, 128, 64, 166912),
    "sm_86": (65536, 48, 16, 102400, 1024, 128, 16, 101376),
    "sm_87": (65536, 48, 16, 167936, 1024, 128, 16, 166912),
    "sm_88": (65536, 48, 16, 102400, 1024, 128, 16, 101376),
    "sm_89": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
    "sm_90": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_90a": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_100": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_100a": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_103": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_103a": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_107": (65536, 64, 16, 335872, 1024, 128, 16, 334848),
    "sm_107a": (65536, 64, 16, 335872, 1024, 128, 16, 334848),
    "sm_110": (65536, 64, 24, 233472, 1024, 128, 24, 232448),
    "sm_110a": (65536, 64, 24, 233472, 1024, 128, 24, 232448),
    "sm_120": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
    "sm_120a": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
    "sm_121": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
    "sm_121a": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
}


def _resolve_sm_hw_caps(arch: str) -> tuple[int, int, int, int, int, int, int, int]:
    key = (arch or "").strip().lower()
    if key in _SM_HW_CAPS:
        return _SM_HW_CAPS[key]
    base = key.rstrip("af")
    if base in _SM_HW_CAPS:
        return _SM_HW_CAPS[base]
    if f"{base}a" in _SM_HW_CAPS:
        return _SM_HW_CAPS[f"{base}a"]
    raise ValueError(f"Unsupported/unknown SM architecture `{arch}` in _SM_HW_CAPS")

_ENTRY_RE = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_FUNC_PROPS_HDR_RE = re.compile(r"Function properties for\s+(\S+)")
_PROPS_RE = re.compile(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
_USED_RE = re.compile(r"Used\s+(\d+)\s+registers")
_BAR_RE = re.compile(r"used\s+(\d+)\s+barriers")
_SMEM_RE = re.compile(r"(\d+)\s+bytes smem")
_CUM_STACK_RE = re.compile(r"(\d+)\s+bytes cumulative stack size")
_CMEM_RE = re.compile(r"(\d+)\s+bytes\s+(cmem\[\d+\])")
_WARN_LINE_RE = re.compile(r"(?:ptxas|nvlink)\s+warning|:\s*warning\b", re.I)

_SASS_LINE_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(?:\{\s*)?(?:@!?U?P(?:T|\d+)\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")


def parse_ptxas_stderr(stderr_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse `ptxas -v` stderr across CUDA 12.4 and 13.x (handles optional barriers/smem/cmem/cum_stack)."""
    entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    cur: dict[str, Any] | None = None
    in_callee_props = False

    for raw in stderr_text.splitlines():
        ln = raw.strip()
        if _WARN_LINE_RE.search(ln):
            warnings.append(ln)
        m_ent = _ENTRY_RE.search(ln)
        if m_ent:
            cur = {
                "kernel": m_ent.group(1),
                "arch": m_ent.group(2),
                "regs": 0,
                "stack_bytes": 0,
                "cum_stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "static_smem_bytes": 0,
                "barriers": None,
                "cmem": {},
            }
            entries.append(cur)
            in_callee_props = False
            continue
        if cur is None:
            continue
        m_fp = _FUNC_PROPS_HDR_RE.search(ln)
        if m_fp:
            callee = m_fp.group(1).strip("'\"")
            in_callee_props = callee != cur["kernel"]
            continue
        m_p = _PROPS_RE.search(ln)
        if m_p:
            if not in_callee_props:
                cur["stack_bytes"] = int(m_p.group(1))
                cur["spill_stores"] = int(m_p.group(2))
                cur["spill_loads"] = int(m_p.group(3))
            continue
        m_u = _USED_RE.search(ln)
        if m_u:
            in_callee_props = False
            cur["regs"] = int(m_u.group(1))
            mb = _BAR_RE.search(ln)
            if mb:
                cur["barriers"] = int(mb.group(1))
            ms = _SMEM_RE.search(ln)
            if ms:
                cur["static_smem_bytes"] = int(ms.group(1))
            mc = _CUM_STACK_RE.search(ln)
            if mc:
                cur["cum_stack_bytes"] = int(mc.group(1))
            for bval, bank in _CMEM_RE.findall(ln):
                cur["cmem"][bank] = int(bval)
    return entries, warnings


def _read_elf64_sections(cubin_path: Path) -> tuple[bytes, bytes, list[tuple[int, str, int, int, int, int, int]]] | None:
    """Parse ELF64 little-endian section headers once. Returns `(buf, shstr, [(idx, name, sh_type, sh_offset, sh_size, sh_link, sh_entsize)])`."""
    try:
        buf = cubin_path.read_bytes()
    except OSError:
        return None
    if len(buf) < 64 or buf[:4] != b"\x7fELF" or buf[4] != 2 or buf[5] != 1:
        return None
    e_shoff = struct.unpack_from("<Q", buf, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64 or e_shstrndx >= e_shnum or e_shoff + e_shnum * e_shentsize > len(buf):
        return None

    def _sh(idx: int) -> tuple[int, int, int, int, int, int]:
        off = e_shoff + idx * e_shentsize
        sh_name, sh_type = struct.unpack_from("<II", buf, off)
        sh_offset, sh_size = struct.unpack_from("<QQ", buf, off + 24)
        sh_link = struct.unpack_from("<I", buf, off + 40)[0]
        sh_entsize = struct.unpack_from("<Q", buf, off + 56)[0]
        return sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize

    _, _, str_off, str_sz, _, _ = _sh(e_shstrndx)
    shstr = buf[str_off : str_off + str_sz]
    secs: list[tuple[int, str, int, int, int, int, int]] = []
    for idx in range(e_shnum):
        sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize = _sh(idx)
        end = shstr.find(b"\x00", sh_name) if 0 <= sh_name < len(shstr) else -1
        sname = shstr[sh_name : (end if end != -1 else len(shstr))].decode("utf-8", errors="replace") if 0 <= sh_name < len(shstr) else ""
        secs.append((idx, sname, sh_type, sh_offset, sh_size, sh_link, sh_entsize))
    return buf, shstr, secs


def _elf_cstr(table: bytes, off: int) -> str:
    if off < 0 or off >= len(table):
        return ""
    end = table.find(b"\x00", off)
    return table[off : (end if end != -1 else len(table))].decode("utf-8", errors="replace")


def _extract_cubin_c4_relocs(cubin_path: Path) -> dict[int, str]:
    """Parse ELF64 `.rel.nv.constant4` / `.rela.nv.constant4` relocations directly from cubin bytes."""
    parsed = _read_elf64_sections(cubin_path)
    if parsed is None:
        return {}
    buf, _shstr, secs = parsed
    out: dict[int, str] = {}
    for _idx, sname, sh_type, sh_offset, sh_size, sh_link, sh_entsize in secs:
        if sname not in (".rel.nv.constant4", ".rela.nv.constant4") or sh_type not in (4, 9) or sh_link >= len(secs):
            continue
        ent_sz = sh_entsize or (24 if sh_type == 4 else 16)
        _, _, _, sym_off, sym_sz, sym_str_idx, sym_entsz = secs[sh_link]
        if sym_str_idx >= len(secs):
            continue
        sym_entsz = sym_entsz or 24
        _, _, _, sstr_off, sstr_sz, _, _ = secs[sym_str_idx]
        symtab = buf[sym_off : sym_off + sym_sz]
        strtab = buf[sstr_off : sstr_off + sstr_sz]
        pos = sh_offset
        end = min(len(buf), sh_offset + sh_size)
        while pos + ent_sz <= end:
            r_offset, r_info = struct.unpack_from("<QQ", buf, pos)
            st_off = (r_info >> 32) * sym_entsz
            if st_off + 4 <= len(symtab):
                st_name = struct.unpack_from("<I", symtab, st_off)[0]
                nm = _elf_cstr(strtab, st_name)
                if nm:
                    out[int(r_offset)] = nm
            pos += ent_sz
    return out


def _extract_cubin_local_funcs(cubin_path: Path) -> dict[str, list[tuple[int, int, str]]]:
    """Parse ELF64 `.symtab` local `STT_FUNC` symbols inside `.text.<entry>` sections."""
    parsed = _read_elf64_sections(cubin_path)
    if parsed is None:
        return {}
    buf, _shstr, secs = parsed
    sec_to_entry = {idx: sname[len(".text."):] for idx, sname, *_ in secs if sname.startswith(".text.")}
    out: dict[str, list[tuple[int, int, str]]] = {}
    for _idx, _sname, sh_type, sh_offset, sh_size, sh_link, sh_entsize in secs:
        if sh_type != 2 or sh_link >= len(secs):  # SHT_SYMTAB == 2
            continue
        ent_sz = sh_entsize or 24
        _, _, _, sstr_off, sstr_sz, _, _ = secs[sh_link]
        strtab = buf[sstr_off : sstr_off + sstr_sz]
        pos = sh_offset
        end = min(len(buf), sh_offset + sh_size)
        while pos + ent_sz <= end:
            st_name, st_info, _st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", buf, pos)
            pos += ent_sz
            if (st_info >> 4) != 0 or (st_info & 0xF) != 2:  # STB_LOCAL (0) & STT_FUNC (2)
                continue
            entry = sec_to_entry.get(st_shndx)
            if not entry:
                continue
            nm = _elf_cstr(strtab, st_name)
            if nm:
                lo = int(st_value)
                out.setdefault(entry, []).append((lo, lo + max(16, int(st_size)), nm))
    return out


def _classify_cubin_local_callee(entry_sym: str, raw_local_sym: str) -> tuple[str, str]:
    """Classify an ELF local FUNC symbol in `.text.<entry>` as `compiler_slowpath` or `user_noinline`."""
    if raw_local_sym.startswith("$__internal_") or "__cuda_sm" in raw_local_sym or "slowpath" in raw_local_sym.lower():
        clean = raw_local_sym.split("$", 2)[-1] if "$" in raw_local_sym else raw_local_sym
        return "compiler_slowpath", clean
    pref = f"${entry_sym}$"
    if raw_local_sym.startswith(pref):
        callee = raw_local_sym[len(pref):]
        if callee and not callee.startswith("__cuda_sm"):
            return "user_noinline", callee
    if raw_local_sym.startswith("$") and raw_local_sym.count("$") >= 2:
        callee = raw_local_sym.rsplit("$", 1)[-1]
        if callee and not callee.startswith("__cuda_sm"):
            return "user_noinline", callee
    return "other", raw_local_sym


def _strip_demangled_params(demangled: str) -> str:
    """Turn `void ns::k_foo<32, true>(int const*, ...)` into `ns::k_foo<32, true>`."""
    s = demangled.strip()
    if s.startswith("void "):
        s = s[5:].strip()
    # Strip trailing balanced `(...)` parameter list (preserving template `<...>`)
    if s.endswith(")"):
        depth = 0
        for i in range(len(s) - 1, -1, -1):
            c = s[i]
            if c == ")":
                depth += 1
            elif c == "(":
                depth -= 1
                if depth == 0:
                    s = s[:i].strip()
                    break
    return s


def _demangle_symbols(names: list[str]) -> dict[str, str]:
    """Batch-demangle C++ kernel symbols via `c++filt` (graceful fallback if unavailable)."""
    uniq = list(dict.fromkeys(n for n in names if n and n.startswith("_Z")))
    if not uniq:
        return {}
    cppfilt = shutil.which("c++filt")
    if not cppfilt:
        return {}
    try:
        r = run_cmd([cppfilt], input_text="\n".join(uniq) + "\n", timeout=15)
        if r.returncode != 0:
            return {}
        lines = r.stdout.splitlines()
        if len(lines) != len(uniq):
            return {}
        return {m: _strip_demangled_params(d) for m, d in zip(uniq, lines, strict=True)}
    except Exception:
        return {}


_REG_CONST_MOV_RE = re.compile(r"^\s*(U?R\d+)\s*,\s*(?:RZ\s*,\s*RZ\s*,\s*)?(0x[0-9a-fA-F]+|\d+)\s*$")
_REG_COPY_MOV_RE = re.compile(r"^\s*(U?R\d+)\s*,\s*(?:RZ\s*,\s*RZ\s*,\s*)?(U?R\d+)(?:\.\w+)?\s*$")
_LDC64_C4_RE = re.compile(r"^\s*(R\d+)\s*,\s*c\[0x4\]\[(R\d+|0x[0-9a-fA-F]+|\d+)\]")
_FIRST_DST_REG_RE = re.compile(r"^\s*(U?R\d+)\b")
_WARP_COLLECTIVE_INTERNAL_RE = re.compile(r"__cuda_(?:sm\d+_)?(?:warpsync|votesync|shflsync|matchsync|reduxsync)(?:$|_)")


def inspect_cubin_sass_metrics(
    sass_text: str,
    graph_cond_c4_offsets: set[int] | None = None,
    local_funcs_by_entry: dict[str, list[tuple[int, int, str]]] | None = None,
    allow_noinline: bool = False,
    allow_noinline_regex: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Count STL, LDL, LDG.U8, LDS.U8, non-trampoline CALL (with ELF-resolved call_details), user `__noinline__` calls, and ELF-proven `cudaGraphSetConditional` calls per function."""
    gc_offsets = set(graph_cond_c4_offsets or ())
    lf_map = local_funcs_by_entry or {}
    allow_ni_pat = re.compile(allow_noinline_regex) if allow_noinline_regex else None
    all_raw_callees: list[str] = []
    for entry_k, spans in lf_map.items():
        for _lo, _hi, rnm in spans:
            kind, cs = _classify_cubin_local_callee(entry_k, rnm)
            if kind == "user_noinline" and cs.startswith("_Z"):
                all_raw_callees.append(cs)
    callee_dmap = _demangle_symbols(all_raw_callees) if all_raw_callees else {}
    per_fn: dict[str, dict[str, Any]] = {}
    for block in re.split(r"Function\s*:\s*", sass_text)[1:]:
        lines = block.splitlines()
        if not lines:
            continue
        sym = lines[0].strip()
        addr_to_op: dict[int, str] = {}
        addr_to_ops: dict[int, str] = {}
        addr_to_idx: dict[int, int] = {}
        insts: list[tuple[int, str, str]] = []
        for ln in lines[1:]:
            m = _SASS_LINE_RE.search(ln)
            if not m:
                continue
            addr = int(m.group(1), 16)
            op = m.group(2)
            ops = m.group(3)
            addr_to_op[addr] = op
            addr_to_ops[addr] = ops
            addr_to_idx[addr] = len(insts)
            insts.append((addr, op, ops))
        stl = ldl = ldg_u8 = lds_u8 = real_calls = exit_tramps = graph_cond_calls = shfl_tramp_spills = 0
        noinline_calls = noinline_allowed_calls = slowpath_calls = 0
        noinline_callees: list[str] = []
        call_details: list[str] = []
        bar_sync_count = 0
        bar_arv_count = 0
        distinct_bar_ids: set[int] = set()
        l1_wipe_spin_loops: list[str] = []
        ldgsts_unawaited_bars: list[str] = []
        bssy_around_bar = 0
        fn_local_spans = lf_map.get(sym, [])
        has_ret = any(op_i == "RET" or op_i.startswith("RET.") for _, op_i, _ in insts)
        has_ldgsts_any = any(op_i.startswith("LDGSTS") for _, op_i, _ in insts)
        has_depbar_any = any(op_i.startswith(("DEPBAR", "LDGDEPBAR")) for _, op_i, _ in insts)
        saw_ldgsts = False
        saw_ldgdepbar_since_ldgsts = False
        saw_depbar_le_since_ldgsts = False
        active_bssy_targets: set[int] = set()
        reg_const: dict[str, int] = {}
        reg_is_gc: set[str] = set()
        for idx_i, (_addr, op, ops) in enumerate(insts):
            base = op.split(".", 1)[0]
            # Tier 3 SASS sync & coherence tracking
            if base == "BSSY":
                m_bt = re.search(r"0x([0-9a-fA-F]+)", ops)
                if m_bt:
                    active_bssy_targets.add(int(m_bt.group(1), 16))
            elif base == "BSYNC" or _addr in active_bssy_targets:
                active_bssy_targets.discard(_addr)
            if op.startswith("LDGSTS"):
                saw_ldgsts = True
                saw_ldgdepbar_since_ldgsts = False
                saw_depbar_le_since_ldgsts = False
            elif op.startswith("LDGDEPBAR"):
                if saw_ldgsts:
                    saw_ldgdepbar_since_ldgsts = True
            elif op.startswith("DEPBAR"):
                if saw_ldgsts:
                    saw_depbar_le_since_ldgsts = True
            elif op.startswith("BAR.SYNC"):
                bar_sync_count += 1
                m_bid = re.match(r"^\s*(0x[0-9a-fA-F]+|\d+)", ops.strip())
                if m_bid:
                    distinct_bar_ids.add(int(m_bid.group(1), 0))
                if active_bssy_targets:
                    bssy_around_bar += 1
                if has_ldgsts_any and saw_ldgsts:
                    if not has_depbar_any:
                        if len(ldgsts_unawaited_bars) < 4:
                            ldgsts_unawaited_bars.append(f"0x{_addr:x}:BAR.SYNC after LDGSTS with 0 DEPBAR/LDGDEPBAR")
                    elif saw_ldgdepbar_since_ldgsts and not saw_depbar_le_since_ldgsts:
                        # Check whether a subsequent LDS/LDSM occurs before any DEPBAR.LE (real unawaited SMEM read)
                        for _na, nop, _nops in insts[idx_i + 1 : idx_i + 32]:
                            if nop.startswith(("DEPBAR", "EXIT", "BAR.SYNC")):
                                break
                            if nop.startswith(("LDS", "LDSM")):
                                if len(ldgsts_unawaited_bars) < 4:
                                    ldgsts_unawaited_bars.append(f"0x{_addr:x}:LDGSTS+LDGDEPBAR->BAR.SYNC->LDS without DEPBAR.LE")
                                break
                saw_ldgsts = False
                saw_ldgdepbar_since_ldgsts = False
                saw_depbar_le_since_ldgsts = False
            elif op.startswith("BAR.ARV"):
                bar_arv_count += 1
                m_bid = re.match(r"^\s*(0x[0-9a-fA-F]+|\d+)", ops.strip())
                if m_bid:
                    distinct_bar_ids.add(int(m_bid.group(1), 0))
            elif op.startswith("BRA") and not op.startswith("BRA.CONV"):
                m_btgt = re.search(r"0x([0-9a-fA-F]+)", ops)
                if m_btgt:
                    btgt = int(m_btgt.group(1), 16)
                    if btgt < _addr and (_addr - btgt) <= 256:
                        body_ops = [op_b for a_b, op_b, _ in insts if btgt <= a_b <= _addr]
                        wipe_ops = [
                            o for o in body_ops
                            if o.startswith(("CCTL.IVALL", "MEMBAR.ALL.GPU", "MEMBAR.ALL.SYS"))
                        ]
                        has_compute_or_store = any(
                            o.startswith(("IMMA", "HMMA", "BMMA", "QMMA", "OMMA", "STS", "LDGSTS", "STG"))
                            for o in body_ops
                        )
                        if wipe_ops and not has_compute_or_store and len(l1_wipe_spin_loops) < 4:
                            uniq_w = ",".join(dict.fromkeys(wipe_ops))
                            l1_wipe_spin_loops.append(f"0x{btgt:x}..0x{_addr:x}({uniq_w})")
            if gc_offsets:
                if op.startswith("LDC.64"):
                    m_ldc = _LDC64_C4_RE.search(ops)
                    if m_ldc:
                        rd, idx_tok = m_ldc.group(1), m_ldc.group(2)
                        off_val = reg_const.get(idx_tok) if idx_tok.startswith("R") else int(idx_tok, 0)
                        reg_const.pop(rd, None)
                        if off_val is not None and off_val in gc_offsets:
                            reg_is_gc.add(rd)
                        else:
                            reg_is_gc.discard(rd)
                elif base in ("MOV", "UMOV") or op.startswith("IMAD.MOV"):
                    m_ci = _REG_CONST_MOV_RE.match(ops)
                    m_cp = _REG_COPY_MOV_RE.match(ops) if not m_ci else None
                    if m_ci:
                        rd = m_ci.group(1)
                        reg_const[rd] = int(m_ci.group(2), 0)
                        reg_is_gc.discard(rd)
                    elif m_cp:
                        rd, rs = m_cp.group(1), m_cp.group(2)
                        if rs in reg_const:
                            reg_const[rd] = reg_const[rs]
                        else:
                            reg_const.pop(rd, None)
                        if rs in reg_is_gc:
                            reg_is_gc.add(rd)
                        else:
                            reg_is_gc.discard(rd)
                    else:
                        m_dst = _FIRST_DST_REG_RE.match(ops)
                        if m_dst:
                            reg_const.pop(m_dst.group(1), None)
                            reg_is_gc.discard(m_dst.group(1))
                elif base not in ("CALL", "STG", "STS", "STL", "BRA", "EXIT", "NOP", "BAR", "WARPSYNC", "BSSY", "BSYNC", "ISETP", "FSETP", "LEPC"):
                    m_dst = _FIRST_DST_REG_RE.match(ops)
                    if m_dst:
                        reg_const.pop(m_dst.group(1), None)
                        reg_is_gc.discard(m_dst.group(1))
            if base == "STL":
                stl += 1
            elif base == "LDL":
                ldl += 1
            elif op.startswith(("LDG.E.U8", "LDG.E.S8", "LDG.U8", "LDG.S8")):
                ldg_u8 += 1
            elif op.startswith(("LDS.U8", "LDS.S8")):
                lds_u8 += 1
            elif base == "CALL":
                # ELF-proven `cudaGraphSetConditional` device-runtime ABI call (`LDC.64 Rd, c[0x4][off] -> CALL.ABS.NOINC Rd`)
                if gc_offsets and "ABS" in op:
                    m_rd = re.match(r"^\s*(R\d+)\b", ops)
                    if m_rd and m_rd.group(1) in reg_is_gc:
                        graph_cond_calls += 1
                        continue
                # ptxas 13+ on sm_80..89 emits `CALL.REL.NOINC 0xADDR` for:
                #   (0) any intra-function non-returning jump when the function has zero RET instructions
                #       (canonical invariant: `!has_ret && is_local`),
                #   (1) EXIT / BSYNC structured convergence jumps (no RET),
                #   (2) loop-exit jump-over-BRA (`tgt == addr + 32` with `BRA` at `addr + 16`),
                #   (3) <=8-inst `WARPSYNC + {SHFL,VOTE,MATCH,REDUX} + RET.REL.NODEC` micro-thunks
                #       (including `LOP3` ballot masks and exact zero-init `HFMA2.MMA Rd, -RZ, RZ, 0, 0`),
                #       and <=4-inst bare `__syncwarp()` thunks (`WARPSYNC + IMAD/MOV/NOP + RET`).
                # Filter all four while keeping real outlined calls (fdiv/__frcp_rn slowpath, __noinline__, CALL.ABS).
                m_tgt = re.search(r"0x([0-9a-fA-F]+)", ops)
                is_shfl_tramp_spill = False
                callee_kind = "unknown"
                callee_disp = ""
                if "REL.NOINC" in op and m_tgt:
                    tgt = int(m_tgt.group(1), 16)
                    # Resolve ELF local callee spans FIRST so user __noinline__ callees are never
                    # swallowed as exit trampolines even when `!has_ret` (tail-exit callee).
                    for lo, hi, rnm in fn_local_spans:
                        if lo <= tgt < hi:
                            callee_kind, cs = _classify_cubin_local_callee(sym, rnm)
                            callee_disp = callee_dmap.get(cs, cs)
                            break
                    if callee_kind != "user_noinline":
                        if callee_kind == "unknown" and not has_ret and tgt in addr_to_op:
                            exit_tramps += 1
                            continue
                        tgt_idx = addr_to_idx.get(tgt)
                        tgt_op = addr_to_op.get(tgt, "")
                        is_jump_over_bra = (
                            callee_kind == "unknown"
                            and tgt_idx is not None
                            and tgt_idx == idx_i + 2
                            and idx_i + 1 < len(insts)
                            and insts[idx_i + 1][1].startswith("BRA")
                        )
                        is_warpsync_thunk = False
                        if not is_jump_over_bra and tgt_idx is not None:
                            thunk_ops: list[tuple[str, str]] = []
                            for step in range(12):
                                if tgt_idx + step >= len(insts):
                                    break
                                _, top, tops = insts[tgt_idx + step]
                                thunk_ops.append((top, tops))
                                if top.startswith("RET"):
                                    break

                            def _is_collective_thunk_ok(x_op: str, x_ops: str) -> bool:
                                base_op = x_op.split(".", 1)[0]
                                if base_op in (
                                    "IMAD", "MOV", "ISETP", "LOP3", "SEL", "WARPSYNC",
                                    "SHFL", "VOTE", "VOTEU", "MATCH", "REDUX", "CREDUX", "RET", "NOP",
                                ):
                                    return True
                                if base_op == "S2R" and re.search(r"\bSR_(?:TID|LANEID)\b", x_ops):
                                    return True
                                return x_op == "HFMA2.MMA" and bool(re.fullmatch(r"R\d+,\s*-RZ,\s*RZ,\s*0,\s*0", x_ops.strip()))

                            def _is_bare_syncwarp_ok(x_op: str) -> bool:
                                return x_op.split(".", 1)[0] in ("IMAD", "MOV", "WARPSYNC", "RET", "NOP")

                            def _is_conv_stub_ok(x_op: str) -> bool:
                                return x_op.startswith(("IMAD.MOV", "MOV", "RET", "NOP"))

                            def _is_bpt_trap_stub_ok(x_op: str) -> bool:
                                return x_op.startswith(("BPT.TRAP", "IMAD.MOV", "MOV", "RET", "NOP"))

                            if thunk_ops and thunk_ops[-1][0].startswith("RET"):
                                has_ws = any(x[0].startswith("WARPSYNC") for x in thunk_ops)
                                has_collective = any(x[0].startswith(("SHFL", "VOTE", "VOTEU", "MATCH", "REDUX", "CREDUX")) for x in thunk_ops)
                                has_local_spill = any(x[0].split(".", 1)[0] in ("STL", "LDL") for x in thunk_ops)
                                if has_local_spill and (has_ws or has_collective):
                                    is_shfl_tramp_spill = True
                                has_bra_conv_prefix = (
                                    (idx_i >= 1 and insts[idx_i - 1][1].startswith("BRA.CONV"))
                                    or (idx_i >= 2 and insts[idx_i - 2][1].startswith("BRA.CONV"))
                                )
                                is_warp_collective_callee = (
                                    callee_kind == "unknown"
                                    or (callee_kind == "compiler_slowpath" and bool(_WARP_COLLECTIVE_INTERNAL_RE.search(callee_disp)))
                                )
                                if is_warp_collective_callee and (not has_local_spill) and len(thunk_ops) <= 12 and has_collective and all(_is_collective_thunk_ok(x[0], x[1]) for x in thunk_ops):
                                    is_warpsync_thunk = True
                                elif is_warp_collective_callee and (not has_local_spill) and has_ws and (not has_collective) and len(thunk_ops) <= 4 and all(_is_bare_syncwarp_ok(x[0]) for x in thunk_ops):
                                    is_warpsync_thunk = True
                                elif callee_kind == "unknown" and (not has_local_spill) and has_bra_conv_prefix and len(thunk_ops) <= 3 and all(_is_conv_stub_ok(x[0]) for x in thunk_ops):
                                    is_warpsync_thunk = True
                                elif (
                                    (not has_local_spill)
                                    and len(thunk_ops) <= 4
                                    and thunk_ops[0][0].startswith("BPT.TRAP")
                                    and all(_is_bpt_trap_stub_ok(x[0]) for x in thunk_ops)
                                ):
                                    is_warpsync_thunk = True
                        next_tgt_is_exit = (
                            callee_kind == "unknown"
                            and tgt_idx is not None
                            and tgt_idx + 1 < len(insts)
                            and insts[tgt_idx + 1][1].startswith("EXIT")
                        )
                        if (
                            is_jump_over_bra
                            or is_warpsync_thunk
                            or (callee_kind == "unknown" and tgt_op.startswith(("EXIT", "BSYNC")))
                            or next_tgt_is_exit
                        ):
                            exit_tramps += 1
                            continue
                        if is_shfl_tramp_spill:
                            shfl_tramp_spills += 1
                if callee_kind == "user_noinline":
                    noinline_calls += 1
                    if callee_disp and callee_disp not in noinline_callees:
                        noinline_callees.append(callee_disp)
                    if (allow_noinline or allow_ni_pat is not None) and (allow_ni_pat is None or allow_ni_pat.search(callee_disp)):
                        noinline_allowed_calls += 1
                        continue
                elif callee_kind == "compiler_slowpath":
                    slowpath_calls += 1
                real_calls += 1
                if len(call_details) < 6:
                    if "REL.NOINC" in op and m_tgt:
                        tgt = int(m_tgt.group(1), 16)
                        if callee_kind == "user_noinline" and callee_disp:
                            call_details.append(f"0x{_addr:x}->{callee_disp}[noinline]")
                        elif callee_kind == "compiler_slowpath" and callee_disp:
                            tag = "[SHFL_TRAMPOLINE_SPILL]" if is_shfl_tramp_spill else ""
                            call_details.append(f"0x{_addr:x}->{callee_disp}[slowpath]{tag}")
                        else:
                            tidx = addr_to_idx.get(tgt)
                            snip = [insts[tidx + s][1] for s in range(4) if tidx is not None and tidx + s < len(insts)]
                            snip_s = ",".join(snip) if snip else "ext"
                            tag = "[SHFL_TRAMPOLINE_SPILL]" if is_shfl_tramp_spill else ""
                            call_details.append(f"0x{_addr:x}->0x{tgt:x}{tag}({snip_s})")
                    else:
                        call_details.append(f"0x{_addr:x}->{op}({ops.strip()[:24]})")
        per_fn[sym] = {
            "sass_inst_count": len(insts),
            "text_kb": round(len(insts) * 16.0 / 1024.0, 2),
            "stl": stl,
            "ldl": ldl,
            "ldg_u8": ldg_u8,
            "lds_u8": lds_u8,
            "calls": real_calls,
            "call_details": call_details,
            "exit_trampolines": exit_tramps,
            "graph_cond_calls": graph_cond_calls,
            "shfl_trampoline_spills": shfl_tramp_spills,
            "noinline_calls": noinline_calls,
            "noinline_allowed_calls": noinline_allowed_calls,
            "noinline_callees": noinline_callees,
            "slowpath_calls": slowpath_calls,
            "bar_sync_count": bar_sync_count,
            "bar_arv_count": bar_arv_count,
            "distinct_bar_ids": sorted(distinct_bar_ids),
            "bssy_around_bar": bssy_around_bar,
            "l1_wipe_spin_loop_count": len(l1_wipe_spin_loops),
            "l1_wipe_spin_loops": l1_wipe_spin_loops,
            "ldgsts_unawaited_bar_count": len(ldgsts_unawaited_bars),
            "ldgsts_unawaited_bars": ldgsts_unawaited_bars,
        }
    return per_fn


def _estimate_occupancy(
    arch: str,
    regs: int,
    smem_bytes: int,
    block_threads: int,
    barriers: int | None = None,
) -> tuple[int, int, float]:
    """Hardware-exact occupancy model (4-subpartition RF + 128B/256B SMEM alignment + barrier limit)."""
    if block_threads <= 0 or block_threads > 1024:
        return 0, 0, 0.0
    max_regs_sm, max_warps_sm, max_ctas_sm, max_smem_sm, res_smem, smem_align, max_bars_sm, max_smem_blk = _resolve_sm_hw_caps(arch)
    warps_per_cta = (block_threads + 31) // 32
    ctas_by_warps = max_warps_sm // warps_per_cta
    max_regs_thread = 255 if arch.strip().lower().startswith("sm_6") else 256
    if regs > max_regs_thread:
        return 0, 0, 0.0
    if regs > 0:
        regs_per_warp = ((regs * 32 + 255) // 256) * 256
        # Hardware allocates warp register slices per SM subpartition (4 schedulers/SM on sm_61..sm_121a).
        warps_per_subp = (max_regs_sm // 4) // max(1, regs_per_warp)
        max_warps_by_regs = warps_per_subp * 4
        ctas_by_regs = max_warps_by_regs // warps_per_cta
    else:
        ctas_by_regs = max_ctas_sm
    if smem_bytes > max_smem_blk:
        return 0, 0, 0.0
    if smem_bytes > 0:
        raw_smem = smem_bytes + res_smem
        tot_smem = ((raw_smem + smem_align - 1) // smem_align) * smem_align
    else:
        tot_smem = res_smem
    ctas_by_smem = (max_smem_sm // tot_smem) if tot_smem > 0 else max_ctas_sm
    ctas_by_bars = (max_bars_sm // barriers) if (barriers is not None and barriers > 0) else max_ctas_sm
    ctas = max(0, min(max_ctas_sm, ctas_by_warps, ctas_by_regs, ctas_by_smem, ctas_by_bars))
    warps = ctas * warps_per_cta
    occ_pct = round(100.0 * warps / max(1, max_warps_sm), 1)
    return ctas, warps, occ_pct


_COMPILE_ERR_LINE_RE = re.compile(
    r"(?:fatal\s+error|(?<![A-Za-z0-9_])error\s*:|ptxas\s+fatal|nvlink\s+fatal|undefined\s+reference|No\s+such\s+file\s+or\s+directory)",
    re.I,
)
_COMPILE_NOISE_LINE_RE = re.compile(
    r"^(?:Remark:\s*The warnings can be suppressed|\d+\s+errors?\s+detected\s+in\s+the\s+compilation\s+of\b)",
    re.I,
)


_INLINE_MANGLED_RE = re.compile(r"\b(_Z[A-Za-z0-9_]+)\b")


def _demangle_inline_text(text: str) -> str:
    """Replace embedded Itanium C++ mangled symbols (`_Z...`) with short demangled names."""
    found = _INLINE_MANGLED_RE.findall(text)
    if not found:
        return text
    dmap = _demangle_symbols(found)
    return _INLINE_MANGLED_RE.sub(lambda m: dmap.get(m.group(1), m.group(1)), text)


def _extract_compile_error_snippet(stderr: str, stdout: str, max_lines: int = 4) -> str:
    """Prioritize real compiler/ptxas error lines over trailing nvcc Remark/summary boilerplate."""
    raw_lines = [ln.strip() for ln in ((stderr or "") + "\n" + (stdout or "")).splitlines() if ln.strip()]
    err_lines = [ln for ln in raw_lines if _COMPILE_ERR_LINE_RE.search(ln) and not _COMPILE_NOISE_LINE_RE.search(ln)]
    if err_lines:
        return _demangle_inline_text(" ; ".join(err_lines[:max_lines]))
    clean = [ln for ln in raw_lines if not _COMPILE_NOISE_LINE_RE.search(ln)]
    return _demangle_inline_text(" ; ".join((clean or raw_lines)[-max_lines:]))


@functools.lru_cache(maxsize=8)
def _host_nvcc_supported_archs(host_nvcc: str) -> frozenset[str] | None:
    """Query host `nvcc` for supported `sm_XX` code targets (`--list-gpu-code`, fallback `--list-gpu-arch`)."""
    archs: set[str] = set()
    for flag, prefix in (("--list-gpu-code", "sm_"), ("--list-gpu-arch", "compute_")):
        try:
            res = run_cmd([host_nvcc, flag], timeout=10)
        except Exception:
            continue
        if res.returncode != 0:
            continue
        for ln in (res.stdout or "").splitlines():
            tok = ln.strip()
            if tok.startswith(prefix):
                archs.add("sm_" + tok[len(prefix):])
        if archs:
            return frozenset(archs)
    return None


def _arch_supported_by_host(arch: str, host_archs: frozenset[str] | set[str]) -> bool:
    """Return True if `arch` (including `sm_90a`/`sm_100a`/`sm_120a`/`sm_121a` variants) is supported by host `nvcc`.
    Family-specific `f` targets (`sm_90f`, `sm_100f`, `sm_120f`, CUDA 12.9+) require exact membership in `host_archs`.
    """
    if arch in host_archs:
        return True
    if len(arch) > 4 and arch[-1] == "a" and arch[:-1] in host_archs:
        return True
    return False


def resolve_ptxas_arch_backends(
    target_archs: list[str],
    *,
    host_nvcc: str | None,
    host_cuobjdump: str | None,
    host_supported_archs: frozenset[str] | set[str] | None,
    prefer_docker_modern: bool = False,
) -> dict[str, str]:
    """Resolve per-arch compiler backend (`host` | `cuda-legacy` | `cuda-modern`) with strict `host -> docker` fallback.

    - Host first: any arch supported by host `nvcc` + `cuobjdump` runs natively on host (including legacy rungs on CUDA 12.4 hosts).
    - Docker fallback: archs unsupported by host `nvcc` (or when host `nvcc`/`cuobjdump` is absent) fall back to
      `cuda-legacy` (for `sm_50..sm_72`) or `cuda-modern` (for `sm_75..sm_121a`).
    - Explicit `--docker-modern` (`prefer_docker_modern=True`) forces modern rungs onto `cuda-modern`.
    """
    host_ready = bool(host_nvcc and host_cuobjdump)
    out: dict[str, str] = {}
    for arch in target_archs:
        if prefer_docker_modern and arch not in LEGACY_RUNGS:
            out[arch] = "cuda-modern"
        elif host_ready and host_supported_archs is not None and _arch_supported_by_host(arch, host_supported_archs):
            out[arch] = "host"
        elif arch in LEGACY_RUNGS:
            out[arch] = "cuda-legacy"
        else:
            out[arch] = "cuda-modern"
    return out


def run_ptxas_matrix(
    source: Path,
    *,
    archs: list[str] | None = None,
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
    max_regs: int | None = None,
    block_threads: int = 128,
    use_fast_math: bool = True,
    allow_noinline: bool = False,
    allow_noinline_regex: str | None = None,
    strict_sync: bool = False,
    legacy_image: str = CUDA_LEGACY_IMAGE_DEFAULT,
    modern_image: str = CUDA_MODERN_IMAGE_DEFAULT,
    prefer_docker_modern: bool = False,
    auto_build: bool | None = None,
    reuse_mode: str | None = None,
    timeout_secs: int = 120,
) -> dict[str, Any]:
    """Compile `source` to cubin across target SM rungs (`sm_61`..`sm_121a`) and fail closed on spills/warnings."""
    if not source.is_file():
        raise RuntimeError(f"CUDA source not found: `{source}`")
    target_archs = archs or list(DEFAULT_RUNGS)
    inc_dirs = [Path(d).resolve() for d in (include_dirs or [])]
    if source.parent.resolve() not in inc_dirs:
        inc_dirs.append(source.parent.resolve())
    for anc in source.resolve().parents:
        if anc.name in ("src", "csrc") and anc not in inc_dirs:
            inc_dirs.append(anc)
            break

    host_nvcc = find_nvidia_bin_optional("nvcc")
    host_cuobjdump = find_nvidia_bin_optional("cuobjdump")
    host_supported = _host_nvcc_supported_archs(host_nvcc) if (host_nvcc and host_cuobjdump) else None
    arch_backends = resolve_ptxas_arch_backends(
        target_archs,
        host_nvcc=host_nvcc,
        host_cuobjdump=host_cuobjdump,
        host_supported_archs=host_supported,
        prefer_docker_modern=prefer_docker_modern,
    )

    needs_legacy_docker = any(b == "cuda-legacy" for b in arch_backends.values())
    needs_modern_docker = any(b == "cuda-modern" for b in arch_backends.values())

    tmp_root = get_work_tmp_root()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_ptxas_", dir=str(tmp_root)))
    exec_tmp = work_dir / "tmp"
    exec_tmp.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    docker_sessions_meta: dict[str, Any] = {}

    required_paths: list[Path] = [source.resolve(), *inc_dirs, work_dir]
    ro_paths: list[Path] = [source.resolve(), *inc_dirs]

    try:
        with contextlib.ExitStack() as stack:
            legacy_sess: DockerExecSession | None = None
            modern_sess: DockerExecSession | None = None

            if needs_legacy_docker:
                legacy_sess = stack.enter_context(
                    acquire_docker_session(
                        "cuda-legacy",
                        image=legacy_image,
                        required_paths=required_paths,
                        rw_paths=[work_dir],
                        ro_paths=ro_paths,
                        reuse_mode=reuse_mode,
                        auto_build=auto_build,
                    )
                )
                docker_sessions_meta["cuda-legacy"] = legacy_sess.meta()
            if needs_modern_docker:
                modern_sess = stack.enter_context(
                    acquire_docker_session(
                        "cuda-modern",
                        image=modern_image,
                        required_paths=required_paths,
                        rw_paths=[work_dir],
                        ro_paths=ro_paths,
                        reuse_mode=reuse_mode,
                        auto_build=auto_build,
                    )
                )
                docker_sessions_meta["cuda-modern"] = modern_sess.meta()

            for arch in target_archs:
                t0 = time.monotonic()
                out_cubin = work_dir / f"out_{arch}.cubin"
                backend = arch_backends[arch]
                nvcc_flags = [
                    "-cubin", "-O3", "-std=c++20",
                    f"-arch={arch}",
                    "-Werror=all-warnings",
                    "-Xptxas=-v,-warn-lmem-usage,-warn-spills,-Werror",
                ]
                if use_fast_math:
                    nvcc_flags.append("--use_fast_math")
                if max_regs is not None and max_regs > 0:
                    nvcc_flags.append(f"-maxrregcount={max_regs}")
                for d in inc_dirs:
                    nvcc_flags.extend(["-I", str(d)])
                for df in (defines or []):
                    nvcc_flags.append(f"-D{df}")
                nvcc_flags.extend([str(source.resolve()), "-o", str(out_cubin)])

                sess = legacy_sess if backend == "cuda-legacy" else (modern_sess if backend == "cuda-modern" else None)
                if sess is not None:
                    tc_label = f"docker:{sess.image}"
                    res = run_in_docker_session(sess, "/usr/local/cuda/bin/nvcc", nvcc_flags, timeout=timeout_secs, env={"TMPDIR": str(exec_tmp)})
                else:
                    assert host_nvcc is not None
                    tc_label = "host_nvcc"
                    res = run_cmd([host_nvcc, *nvcc_flags], timeout=timeout_secs)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                entries, warns = parse_ptxas_stderr((res.stderr or "") + "\n" + (res.stdout or ""))

                if res.returncode != 0:
                    err_snip = _extract_compile_error_snippet(res.stderr or "", res.stdout or "")
                    fail_dmap = _demangle_symbols([e["kernel"] for e in entries]) if entries else {}
                    extra_viols: list[str] = []
                    max_stk = max((e["stack_bytes"] for e in entries), default=0)
                    max_spl_st = max((e["spill_stores"] for e in entries), default=0)
                    max_spl_ld = max((e["spill_loads"] for e in entries), default=0)
                    if max_stk > 0:
                        extra_viols.append(f"STACK({max_stk}B)")
                    if max_spl_st > 0 or max_spl_ld > 0:
                        extra_viols.append(f"SPILL(st={max_spl_st}B,ld={max_spl_ld}B)")
                    extra_viols.append(f"COMPILE_FAILED(rc={res.returncode})")
                    failures.append(f"{arch} ({tc_label}): {', '.join(extra_viols)} | {err_snip}")
                    single_mangled = entries[0]["kernel"] if len(entries) == 1 else ""
                    single_display = fail_dmap.get(single_mangled, single_mangled) if single_mangled else "<compile_error>"
                    rows.append({
                        "arch": arch, "toolchain": tc_label,
                        "kernel": single_display,
                        "kernel_mangled": single_mangled,
                        "regs": entries[0]["regs"] if len(entries) == 1 else 0,
                        "stack_bytes": max_stk, "spill_stores": max_spl_st, "spill_loads": max_spl_ld,
                        "static_smem_bytes": entries[0]["static_smem_bytes"] if len(entries) == 1 else 0,
                        "stl": 0, "ldl": 0, "calls": 0,
                        "exit_trampolines": 0,
                        "ptxas_warnings": [_demangle_inline_text(w) for w in warns],
                        "violations": extra_viols,
                        "elapsed_ms": elapsed_ms,
                    })
                    continue

                # Run cuobjdump -sass inside the same warm session (or host) to verify 0 STL/LDL and non-trampoline CALL
                sass_map: dict[str, dict[str, int]] = {}
                if out_cubin.is_file():
                    c4_relocs = _extract_cubin_c4_relocs(out_cubin)
                    local_funcs = _extract_cubin_local_funcs(out_cubin)
                    gc_c4_offsets = {off for off, sname in c4_relocs.items() if sname == "cudaGraphSetConditional"}
                    if sess is not None:
                        cres = run_in_docker_session(sess, "/usr/local/cuda/bin/cuobjdump", ["-sass", str(out_cubin)], timeout=60, env={"TMPDIR": str(exec_tmp)})
                    else:
                        assert host_cuobjdump is not None
                        cres = run_cmd([host_cuobjdump, "-sass", str(out_cubin)], timeout=60)
                    if cres.returncode == 0:
                        sass_map = inspect_cubin_sass_metrics(
                            cres.stdout,
                            graph_cond_c4_offsets=gc_c4_offsets,
                            local_funcs_by_entry=local_funcs,
                            allow_noinline=allow_noinline,
                            allow_noinline_regex=allow_noinline_regex,
                        )
                    else:
                        err_cu = (cres.stderr or cres.stdout or "").strip()[:200]
                        failures.append(f"{arch}: CUOBJDUMP_FAILED(rc={cres.returncode}) | {err_cu}")

                if not entries:
                    failures.append(f"{arch}: 0 entry kernels found in ptxas output")
                if warns:
                    failures.append(f"{arch}: PTXAS_WARNINGS({len(warns)}) | {_demangle_inline_text(warns[0])[:160]}")
                demangled_map = _demangle_symbols([e["kernel"] for e in entries])
                for ent in entries:
                    mangled_k = ent["kernel"]
                    display_k = demangled_map.get(mangled_k, mangled_k)
                    sm = sass_map.get(mangled_k, {})
                    stl = int(sm.get("stl", 0))
                    ldl = int(sm.get("ldl", 0))
                    calls = int(sm.get("calls", 0))
                    call_details = list(sm.get("call_details") or [])
                    tramps = int(sm.get("exit_trampolines", 0))
                    gc_calls = int(sm.get("graph_cond_calls", 0))
                    shfl_tramp_spills = int(sm.get("shfl_trampoline_spills", 0))
                    noinline_calls = int(sm.get("noinline_calls", 0))
                    noinline_allowed = int(sm.get("noinline_allowed_calls", 0))
                    noinline_callees = list(sm.get("noinline_callees") or [])
                    slowpath_calls = int(sm.get("slowpath_calls", 0))
                    l1_wipe_loops = list(sm.get("l1_wipe_spin_loops") or [])
                    ldgsts_unawaited = list(sm.get("ldgsts_unawaited_bars") or [])
                    sass_inst_count = int(sm.get("sass_inst_count", 0))
                    text_kb = float(sm.get("text_kb", 0.0))
                    ctas, warps, occ = _estimate_occupancy(arch, ent["regs"], ent["static_smem_bytes"], block_threads, ent.get("barriers"))
                    viols: list[str] = []
                    sync_warns: list[str] = []
                    icache_warns: list[str] = []
                    if text_kb > 64.0:
                        icache_warns.append(
                            f"ICACHE_BLOAT_RISK({sass_inst_count}i/{text_kb:.1f}KB>64KB:cap #pragma unroll; See KB recipe `pragma-unroll-sra-mlp-icache-rf-and-smem-rules`)"
                        )
                    if ldgsts_unawaited:
                        viols.append(f"CP_ASYNC_MISSING_WAIT({';'.join(ldgsts_unawaited[:2])}; See KB recipe `compute-sanitizer-cp-async-and-divergent-sync-hazards`)")
                    if l1_wipe_loops:
                        msg_l1 = f"L1_WIPE_IN_SPIN_LOOP({';'.join(l1_wipe_loops[:2])}; See KB recipe `megakernel-grid-barrier-cctl-ivall-vs-cuda-graph-conditionals`)"
                        sync_warns.append(msg_l1)
                        if strict_sync:
                            viols.append(msg_l1)
                    if ent["stack_bytes"] > 0 or ent["cum_stack_bytes"] > 0:
                        viols.append(f"STACK({ent['stack_bytes']}B/cum={ent['cum_stack_bytes']}B)")
                    if ent["spill_stores"] > 0 or ent["spill_loads"] > 0:
                        viols.append(f"SPILL(st={ent['spill_stores']}B,ld={ent['spill_loads']}B)")
                    if stl > 0 or ldl > 0:
                        viols.append(f"SASS_SPILL(STL={stl},LDL={ldl})")
                    if shfl_tramp_spills > 0:
                        viols.append(f"SHFL_TRAMPOLINE_SPILL({shfl_tramp_spills}:hoist shfl.sync out of divergent branch; See KB recipe `ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap`)")
                    if calls > 0:
                        det = f":{';'.join(call_details[:2])}" if call_details else ""
                        hint = ""
                        if (
                            not allow_noinline
                            and allow_noinline_regex is None
                            and noinline_calls == calls
                            and slowpath_calls == 0
                            and shfl_tramp_spills == 0
                            and ent["stack_bytes"] == 0
                            and ent["cum_stack_bytes"] == 0
                            and stl == 0
                            and ldl == 0
                        ):
                            hint = ";0B-stack user __noinline__ — pass --allow-noinline if intentional"
                        viols.append(f"OUTLINED_CALL({calls}{det}{hint})")
                    if max_regs is not None and ent["regs"] > max_regs:
                        viols.append(f"REG_CAP({ent['regs']}>{max_regs})")
                    if viols:
                        failures.append(f"{arch} {display_k}: {', '.join(viols)}")
                    rows.append({
                        "arch": arch,
                        "toolchain": tc_label,
                        "kernel": display_k,
                        "kernel_mangled": mangled_k,
                        "regs": ent["regs"],
                        "stack_bytes": ent["stack_bytes"],
                        "cum_stack_bytes": ent["cum_stack_bytes"],
                        "spill_stores": ent["spill_stores"],
                        "spill_loads": ent["spill_loads"],
                        "static_smem_bytes": ent["static_smem_bytes"],
                        "barriers": ent["barriers"],
                        "cmem0_bytes": ent["cmem"].get("cmem[0]", 0),
                        "stl": stl,
                        "ldl": ldl,
                        "calls": calls,
                        "call_details": call_details,
                        "exit_trampolines": tramps,
                        "graph_cond_calls": gc_calls,
                        "shfl_trampoline_spills": shfl_tramp_spills,
                        "noinline_calls": noinline_calls,
                        "noinline_allowed_calls": noinline_allowed,
                        "noinline_callees": noinline_callees,
                        "slowpath_calls": slowpath_calls,
                        "ctas_per_sm": ctas,
                        "warps_per_sm": warps,
                        "occupancy_pct": occ,
                        "ptxas_warnings": warns,
                        "sync_warnings": sync_warns,
                        "icache_warnings": icache_warns,
                        "sass_inst_count": sass_inst_count,
                        "text_kb": text_kb,
                        "l1_wipe_spin_loop_count": len(l1_wipe_loops),
                        "ldgsts_unawaited_bar_count": len(ldgsts_unawaited),
                        "distinct_bar_ids": list(sm.get("distinct_bar_ids") or []),
                        "violations": viols,
                        "elapsed_ms": elapsed_ms,
                    })

        from .kb_routing import surface_kb_pairs_for_signals

        ptxas_signals: list[str] = []
        for r in rows:
            for v in (r.get("violations") or ()):
                ptxas_signals.append(str(v))
            for w in (r.get("icache_warnings") or ()):
                ptxas_signals.append(str(w))
            if int(r.get("regs") or 0) >= 240 and int(r.get("stack_bytes") or 0) > 0:
                ptxas_signals.append("PTXAS_SPILL")
        kb_guidance = surface_kb_pairs_for_signals(ptxas_signals, max_pairs=4)
        return {
            "kind": "ptxas_matrix",
            "source": str(source),
            "archs": target_archs,
            "docker_sessions": docker_sessions_meta,
            "passed": len(failures) == 0,
            "row_count": len(rows),
            "rows": rows,
            "failures": failures,
            "kb_guidance": kb_guidance,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

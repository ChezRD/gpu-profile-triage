"""ELF64 cubin parsing, `ptxas -v` stderr parsing, BBCFG sync inspection, and SASS metrics."""
from __future__ import annotations

import re
import shutil
import struct
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

from ..common import find_nvidia_bin_optional, get_work_tmp_root, run_cmd

_ENTRY_RE = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_FUNC_PROPS_HDR_RE = re.compile(r"Function properties for\s+(\S+)")
_PROPS_RE = re.compile(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
_USED_RE = re.compile(r"Used\s+(\d+)\s+registers")
_BAR_RE = re.compile(r"used\s+(\d+)\s+barriers")
_SMEM_RE = re.compile(r"(\d+)\s+bytes smem")
_CUM_STACK_RE = re.compile(r"(\d+)\s+bytes cumulative stack size")
_CMEM_RE = re.compile(r"(\d+)\s+bytes\s+(cmem\[\d+\])")
_WARN_LINE_RE = re.compile(r"(?:ptxas|nvlink)\s+warning|:\s*warning\b", re.IGNORECASE)
_PTXAS_HAZARD_CODE_RE = re.compile(r"\b(C75(?:12|15|18|19|20))\b")
_ELF_NORM_INTERNAL_RE = re.compile(r"(_INTERNAL_|__nv_static_\d+__)[0-9a-f]{8}")
_ELF_NORM_HASH_RE = re.compile(r"_[0-9a-f]{8}_\d+(?=_|$)")
_PTXAS_SPLIT_COMPILE_CACHE: dict[str, bool] = {}

_SASS_LINE_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(?:\{\s*)?(?:@!?U?P(?:T|\d+)\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")



def detect_ptxas_hazard_codes(warnings: list[str]) -> list[str]:
    """Return unique Hopper/Blackwell WGMMA/pipeline hazard codes (`C7512..C7520`) found in ptxas output."""
    found: list[str] = []
    seen: set[str] = set()
    for w in warnings:
        for m in _PTXAS_HAZARD_CODE_RE.finditer(w):
            code = m.group(1)
            if code not in seen:
                seen.add(code)
                found.append(code)
    return found


def elf_section_sha256_hashes(binary_or_cubin: Path, *, cuobjdump_bin: str | None = None) -> dict[tuple[str, str], int]:
    """Return `{(normalized_section_name, sha256_16): count}` for `.text.*` and `.nv.constant*` ELF64 sections."""
    import hashlib
    from collections import Counter

    counts: Counter[tuple[str, str]] = Counter()

    def _hash_cubin(cb: Path) -> bool:
        parsed = _read_elf64_sections(cb)
        if parsed is None:
            return False
        buf, _shstr, secs = parsed
        matched = False
        for _idx, sname, sh_type, sh_offset, sh_size, _sh_link, _sh_entsize in secs:
            if sh_type == 8:  # SHT_NOBITS
                continue
            if sname.startswith((".text.", ".nv.constant")):
                norm = _ELF_NORM_INTERNAL_RE.sub(r"\1", _ELF_NORM_HASH_RE.sub("_H", sname))
                digest = hashlib.sha256(buf[sh_offset : sh_offset + sh_size]).hexdigest()[:16]
                counts[(norm, digest)] += 1
                matched = True
        return matched

    if binary_or_cubin.suffix == ".cubin" and _hash_cubin(binary_or_cubin):
        return dict(counts)
    cuobj = cuobjdump_bin or find_nvidia_bin_optional("cuobjdump")
    if not cuobj:
        _hash_cubin(binary_or_cubin)
        return dict(counts)
    with tempfile.TemporaryDirectory(prefix="gd_elfhash_", dir=str(get_work_tmp_root())) as td:
        res = run_cmd([cuobj, "-xelf", "all", str(binary_or_cubin.resolve())], cwd=Path(td), timeout=60)
        if res.returncode == 0:
            for cb in sorted(Path(td).glob("*.cubin")):
                _hash_cubin(cb)
    if not counts:
        _hash_cubin(binary_or_cubin)
    return dict(counts)


def elf_section_sha256_diff(path_a: Path, path_b: Path, *, cuobjdump_bin: str | None = None) -> dict[str, Any]:
    """Compare normalized `.text.*`/`.nv.constant*` ELF64 section SHA-256 hashes between two cubins/binaries."""
    from collections import Counter

    ha = Counter(elf_section_sha256_hashes(path_a, cuobjdump_bin=cuobjdump_bin))
    hb = Counter(elf_section_sha256_hashes(path_b, cuobjdump_bin=cuobjdump_bin))
    only_a = ha - hb
    only_b = hb - ha
    diff_n = sum(only_a.values()) + sum(only_b.values())
    return {
        "identical": diff_n == 0 and (sum(ha.values()) > 0 or sum(hb.values()) > 0),
        "sections_a": sum(ha.values()),
        "sections_b": sum(hb.values()),
        "diff_sections": diff_n,
        "only_a": [{"section": k[0], "sha256_16": k[1], "count": v} for k, v in sorted(only_a.items())],
        "only_b": [{"section": k[0], "sha256_16": k[1], "count": v} for k, v in sorted(only_b.items())],
    }


def parse_ptxas_stderr(stderr_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse `ptxas -v` stderr across CUDA 12.4 and 13.x (handles optional barriers/smem/cmem/cum_stack)."""
    entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    cur: dict[str, Any] | None = None
    in_callee_props = False

    for raw in stderr_text.splitlines():
        ln = raw.strip()
        if _WARN_LINE_RE.search(ln) or _PTXAS_HAZARD_CODE_RE.search(ln):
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


def _extract_cubin_static_smem(cubin_path: Path) -> dict[str, int]:
    """Read exact per-entry static SMEM bytes from ELF64 `.nv.shared.<entry>` section headers."""
    parsed = _read_elf64_sections(cubin_path)
    if parsed is None:
        return {}
    _buf, _shstr, secs = parsed
    out: dict[str, int] = {}
    for _idx, sname, _sh_type, _sh_offset, sh_size, _sh_link, _sh_entsize in secs:
        if sname.startswith(".nv.shared."):
            out[sname[len(".nv.shared."):]] = int(sh_size)
    return out


_ELF_NVINFO_RE = re.compile(r"^\s*\.nv\.info\.(\S+)\s*$")
_ELF_ATTR_RE = re.compile(r"^\s*Attribute:\s*(\S+)\s*$")
_ELF_VAL_HEX_RE = re.compile(r"^\s*Value:\s*(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s*$")


def _parse_cubin_thread_attrs(elf_text: str) -> tuple[dict[str, int], dict[str, int]]:
    """Extract per-entry `EIATTR_MAX_THREADS` and `EIATTR_REQNTID` block sizes (x*y*z) from `cuobjdump -elf`."""
    max_t: dict[str, int] = {}
    req_t: dict[str, int] = {}
    cur_entry: str | None = None
    cur_attr: str | None = None
    for ln in elf_text.splitlines():
        m_sec = _ELF_NVINFO_RE.match(ln)
        if m_sec:
            cur_entry = m_sec.group(1)
            cur_attr = None
            continue
        if ln.startswith((".nv.", ".text.")):
            cur_entry = None
            cur_attr = None
            continue
        if cur_entry is None:
            continue
        m_attr = _ELF_ATTR_RE.match(ln)
        if m_attr:
            nm = m_attr.group(1)
            cur_attr = nm if nm in ("EIATTR_MAX_THREADS", "EIATTR_REQNTID") else None
            continue
        if cur_attr is not None:
            m_val = _ELF_VAL_HEX_RE.match(ln)
            if m_val:
                prod = int(m_val.group(1), 16) * int(m_val.group(2), 16) * int(m_val.group(3), 16)
                if 1 <= prod <= 1024:
                    if cur_attr == "EIATTR_REQNTID":
                        req_t[cur_entry] = prod
                    else:
                        max_t[cur_entry] = prod
                cur_attr = None
    return max_t, req_t


def _parse_cubin_max_threads(elf_text: str) -> dict[str, int]:
    """Extract per-entry `__launch_bounds__` / `EIATTR_MAX_THREADS` block size (x*y*z) from `cuobjdump -elf`."""
    max_t, _req_t = _parse_cubin_thread_attrs(elf_text)
    return max_t


_DOT_SUBGRAPH_RE = re.compile(r'subgraph\s+"cluster_([^"]+)"\s*\{')
_DOT_EDGE_RE = re.compile(r'^"([^"]+)"(?::[^ ]+)?\s*->\s*"([^"]+)"')
_BBCFG_WARP_OP_RE = re.compile(r"^\s*(@!?P\d+\s+)?(SHFL|VOTE|VOTEU|REDUX|WARPSYNC)\b")
_BBCFG_BSSY_RE = re.compile(r"\bBSSY\s+(B\d+)\s*,\s*`\(([^)]+)\)")
_BBCFG_BSYNC_RE = re.compile(r"\bBSYNC\s+(B\d+)")
_BBCFG_BAR_SYNC_RE = re.compile(r"\bBAR\.SYNC\b")
_BBCFG_BAR_ANY_RE = re.compile(r"\b(?:BAR\.SYNC|BAR\.ARV|WARPSYNC)\b")
_BBCFG_STS_RE = re.compile(r"\bSTS(?:\.\w+)?\b")
_BBCFG_LDS_RE = re.compile(r"\b(?:LDS|LDSM)(?:\.\w+)?\b")


def inspect_bbcfg_sync_hazards(dot_text: str) -> dict[str, dict[str, Any]]:
    """Analyze `nvdisasm -bbcfg` DOT output for CFG-level warp/barrier/SMEM sync hazards.

    NOTE: Does NOT inspect shuffle mask bits (ptxas 13.5 strips literal masks from `SHFL.*`).
    Reports per-entry:
      - `pred_warp_ops`: `SHFL`/`VOTE`/`VOTEU`/`REDUX`/`WARPSYNC` guarded by non-uniform `@P*` predicate.
      - `bssy_bar_crossings`: `BAR.SYNC` reachable inside an active `BSSY .. BSYNC` region across CFG blocks.
      - `sts_lds_no_bar`: `STS` reaching `LDS`/`LDSM` in the same or successor block without `BAR.SYNC`/`BAR.ARV`/`WARPSYNC`.
    """
    out: dict[str, dict[str, Any]] = {}
    parts = _DOT_SUBGRAPH_RE.split(dot_text)
    # `split` yields [preamble, sym1, body1, sym2, body2, ...]
    for i in range(1, len(parts) - 1, 2):
        sym = parts[i].strip()
        if sym.startswith("$__internal_"):
            continue
        body = parts[i + 1]
        # Stop at matching closing brace of this subgraph
        depth = 1
        end_pos = len(body)
        for idx_c, ch in enumerate(body):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_pos = idx_c
                    break
        sub = body[:end_pos]

        nodes: dict[str, list[str]] = {}
        edges: dict[str, list[str]] = {}
        pending_node: str | None = None
        entry_node: str | None = None

        for raw_ln in sub.splitlines():
            s = raw_ln.strip()
            me = _DOT_EDGE_RE.match(s)
            if me:
                edges.setdefault(me.group(1), []).append(me.group(2))
                continue
            m_id = re.fullmatch(r'"([^"]+)"', s)
            if m_id:
                pending_node = m_id.group(1)
                if entry_node is None:
                    entry_node = pending_node
                continue
            if s.startswith('[label="{') and pending_node is not None:
                # Unescape Graphviz `\ ` and `\l` separators from `nvdisasm -bbcfg`
                inner = s[len('[label="{') :].rstrip('"]}')
                inner = inner.replace("\\l", "\n").replace("\\ ", " ").replace("\\[", "[").replace("\\]", "]").replace("\\<", "<").replace("\\>", ">")
                insns: list[str] = []
                for il in inner.splitlines():
                    il_s = il.replace("<entry>", "").replace("|<exit0>", "").replace("|<exit1>", "").strip()
                    if not il_s or il_s.startswith(".") or il_s.endswith(":"):
                        continue
                    # Strip leading `|...>` Graphviz port tags if any
                    il_s = re.sub(r"^(?:\|?<[^>]+>)+", "", il_s).strip()
                    if il_s:
                        insns.append(il_s)
                nodes[pending_node] = insns
                pending_node = None

        pred_warp_ops: list[str] = []
        for nid, insns in nodes.items():
            for ins in insns:
                mw = _BBCFG_WARP_OP_RE.match(ins)
                if mw and mw.group(1):
                    pred_warp_ops.append(f"{nid}:{ins[:80]}")

        # CFG dataflow: track active `BSSY` barrier registers (`B0..Bn`) and un-synced `STS` across basic blocks.
        bssy_bar_crossings: list[str] = []
        sts_lds_no_bar: list[str] = []
        if entry_node and entry_node in nodes:
            in_bssy: dict[str, frozenset[str]] = {entry_node: frozenset()}
            in_sts: dict[str, bool] = {entry_node: False}
            wq: deque[str] = deque([entry_node])
            iters = 0
            max_iters = max(64, len(nodes) * 16)
            while wq and iters < max_iters:
                iters += 1
                u = wq.popleft()
                active_b = set(in_bssy.get(u, frozenset()))
                sts_live = bool(in_sts.get(u, False))
                for ins in nodes.get(u, ()):
                    mb = _BBCFG_BSSY_RE.search(ins)
                    if mb:
                        active_b.add(mb.group(1))
                    ms = _BBCFG_BSYNC_RE.search(ins)
                    if ms:
                        active_b.discard(ms.group(1))
                    if _BBCFG_BAR_SYNC_RE.search(ins) and active_b:
                        tag = f"{u}:{ins[:60]}({','.join(sorted(active_b))})"
                        if tag not in bssy_bar_crossings:
                            bssy_bar_crossings.append(tag)
                    if _BBCFG_BAR_ANY_RE.search(ins):
                        sts_live = False
                    elif _BBCFG_LDS_RE.search(ins) and sts_live:
                        tag = f"{u}:{ins[:60]}"
                        if tag not in sts_lds_no_bar:
                            sts_lds_no_bar.append(tag)
                    if _BBCFG_STS_RE.search(ins):
                        sts_live = True
                fb = frozenset(active_b)
                for v in edges.get(u, ()):
                    if v not in nodes:
                        continue
                    prev_b = in_bssy.get(v)
                    prev_s = in_sts.get(v)
                    nxt_b = fb if prev_b is None else (prev_b | fb)
                    nxt_s = sts_live if prev_s is None else (prev_s or sts_live)
                    if nxt_b != prev_b or nxt_s != prev_s:
                        in_bssy[v] = nxt_b
                        in_sts[v] = nxt_s
                        wq.append(v)

        out[sym] = {
            "pred_warp_ops": pred_warp_ops[:6],
            "bssy_bar_crossings": bssy_bar_crossings[:6],
            "sts_lds_no_bar": sts_lds_no_bar[:6],
        }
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
                            for step in range(64):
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

                            def _is_bpt_trap_stub_ok(x_op: str, x_ops: str) -> bool:
                                if x_op.startswith(("BPT.TRAP", "IMAD.MOV", "MOV", "RET", "NOP")):
                                    return True
                                return x_op in ("HFMA2", "HFMA2.MMA") and bool(
                                    re.fullmatch(r"R\d+,\s*-RZ,\s*RZ,\s*0,\s*0", x_ops.strip())
                                )

                            if thunk_ops and thunk_ops[-1][0].startswith("RET"):
                                has_ws = any(x[0].startswith("WARPSYNC") for x in thunk_ops)
                                has_collective = any(x[0].startswith(("SHFL", "VOTE", "VOTEU", "MATCH", "REDUX", "CREDUX")) for x in thunk_ops)
                                has_local_spill = any(x[0].split(".", 1)[0] in ("STL", "LDL") for x in thunk_ops)
                                if (has_local_spill and (has_ws or has_collective)) or (
                                    callee_kind == "compiler_slowpath"
                                    and bool(_WARP_COLLECTIVE_INTERNAL_RE.search(callee_disp))
                                    and len(thunk_ops) > 12
                                ):
                                    is_shfl_tramp_spill = True
                                has_bra_conv_prefix = (
                                    (idx_i >= 1 and insts[idx_i - 1][1].startswith("BRA.CONV"))
                                    or (idx_i >= 2 and insts[idx_i - 2][1].startswith("BRA.CONV"))
                                )
                                is_warp_collective_callee = (
                                    callee_kind == "unknown"
                                    or (callee_kind == "compiler_slowpath" and bool(_WARP_COLLECTIVE_INTERNAL_RE.search(callee_disp)))
                                )
                                if (is_warp_collective_callee and (not has_local_spill) and len(thunk_ops) <= 12 and has_collective and all(_is_collective_thunk_ok(x[0], x[1]) for x in thunk_ops)) or (is_warp_collective_callee and (not has_local_spill) and has_ws and (not has_collective) and len(thunk_ops) <= 4 and all(_is_bare_syncwarp_ok(x[0]) for x in thunk_ops)) or (callee_kind == "unknown" and (not has_local_spill) and has_bra_conv_prefix and len(thunk_ops) <= 3 and all(_is_conv_stub_ok(x[0]) for x in thunk_ops)) or (
                                    (not has_local_spill)
                                    and len(thunk_ops) <= 4
                                    and thunk_ops[0][0].startswith("BPT.TRAP")
                                    and all(_is_bpt_trap_stub_ok(x[0], x[1]) for x in thunk_ops)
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



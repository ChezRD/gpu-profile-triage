"""Thin loader for pure-C11 multi-rung / multi-device CUDA Driver API runtime templates."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .codegen_core import resolve_template_dir
from .codegen_regime_basis import RUNG_CAPABILITY_DAG, isa_features_to_mask

_COMMON_RT_DIR = resolve_template_dir("common_runtime")
_CUDA_RT_DIR = resolve_template_dir("runtime", "cuda")


def render_cg_runtime_loader_h() -> str:
    """Return static pure-C11 header `templates/common/runtime/cg_runtime_loader.h`."""
    return (_COMMON_RT_DIR / "cg_runtime_loader.h").read_text(encoding="utf-8")


def _c_str(s: str) -> str:
    esc = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{esc}"'


def _ident(s: str) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s)


def _render_rung_tables(
    emitted_rungs: list[str],
    rung_meta: dict[str, dict[str, Any]],
) -> tuple[str, str, int]:
    lines: list[str] = []
    rung_refs: list[str] = []
    for r in emitted_rungs:
        meta = rung_meta[r]
        rid = _ident(r)
        cap = RUNG_CAPABILITY_DAG.get(r) or {}
        sup_mask = isa_features_to_mask(cap.get("supported_isa_features") or ())
        stems: list[str] = []
        stem_to_idx: dict[str, int] = {}
        for k in meta["kernels"]:
            stem = Path(str(k["path"])).stem
            if stem not in stem_to_idx:
                stem_to_idx[stem] = len(stems)
                stems.append(stem)

        lines.append(f"static const char* const k_rt_mods_{rid}[{max(1, len(stems))}] = {{")
        lines.extend([f"    {_c_str(st)}," for st in stems] or ["    NULL,"])
        lines.append("};")

        rtabs = meta.get("role_tables") or {}
        role_rows: list[str] = []
        var_launch_by_sym: dict[str, tuple[int, int, int, int]] = {}
        sym_to_mod: dict[str, int] = {}
        for k in meta["kernels"]:
            midx = stem_to_idx[Path(str(k["path"])).stem]
            for kn, _decl in k["decls"]:
                sym_to_mod[kn] = midx

        for k in meta["kernels"]:
            rl = str(k["role"])
            rt = rtabs.get(rl) or {}
            vlist = list(rt.get("variants") or [])
            vid = _ident(f"{r}_{rl}")
            if vlist:
                lines.append(f"static const CgRtVariantDesc k_rt_vars_{vid}[{len(vlist)}] = {{")
                for v in vlist:
                    tl = v.get("tile") or {}
                    ln = v.get("launch") or {}
                    rb = v.get("regime_bounds") or {}
                    vsym = str(v.get("symbol") or "")
                    ltup = (
                        int(ln.get("threads_per_cta") or 128),
                        int(ln.get("min_blocks_per_sm") or 1),
                        int(ln.get("max_regs") or 128),
                        int(ln.get("static_smem_bytes") or 0),
                    )
                    if vsym:
                        var_launch_by_sym[vsym] = ltup
                    red_sym = str(v.get("two_stage_reduce_symbol") or "")
                    if red_sym:
                        var_launch_by_sym[red_sym] = ltup
                    lines.append(
                        f"    {{{_c_str(vsym)}, {int(tl.get('bm') or 64)}, {int(tl.get('bn') or 64)}, "
                        f"{int(tl.get('bk') or 64)}, {int(tl.get('split_k') or 1)}, "
                        f"{ltup[0]}, {ltup[1]}, {ltup[2]}, {ltup[3]}, {int(ln.get('dyn_smem_bytes') or 0)}, "
                        f"{int(rb.get('min_m') or 1)}, {int(rb.get('max_m') or 0)}, "
                        f"{int(v.get('required_isa_mask') or 0)}u}},"
                    )
                lines.append("};")
                vptr = f"k_rt_vars_{vid}"
            else:
                vptr = "NULL"
            tsha = str(rt.get("table_sha256") or "")
            role_rows.append(f"    {{{_c_str(rl)}, {_c_str(tsha)}, {vptr}, {len(vlist)}}},")

        lines.append(f"static const CgRtRoleTable k_rt_roles_{rid}[{max(1, len(role_rows))}] = {{")
        lines.extend(role_rows or ["    {NULL, NULL, NULL, 0},"])
        lines.append("};")

        sorted_vs = sorted(var_launch_by_sym.keys(), key=len, reverse=True)
        sym_entries: list[str] = []
        seen_sym: set[str] = set()
        for k in meta["kernels"]:
            k_def = (
                int(k.get("threads") or 128),
                int(k.get("min_ctas") or 1),
                int(k.get("max_regs") or 128),
                int(k.get("static_smem_bytes") or 0),
            )
            for kn, _decl in k["decls"]:
                if kn in seen_sym:
                    continue
                seen_sym.add(kn)
                ltup = var_launch_by_sym.get(kn)
                if ltup is None:
                    ltup = k_def
                    for pfx in sorted_vs:
                        if kn.startswith(pfx + "_"):
                            ltup = var_launch_by_sym[pfx]
                            break
                sym_entries.append(
                    f"    {{{_c_str(kn)}, {sym_to_mod[kn]}, {ltup[0]}, {ltup[1]}, {ltup[2]}, {ltup[3]}}},"
                )
        lines.append(f"static const CgRtSymEntry k_rt_syms_{rid}[{max(1, len(sym_entries))}] = {{")
        lines.extend(sym_entries or ["    {NULL, 0, 0, 0, 0, 0},"])
        lines.append("};")

        rs_entries: list[str] = []
        seen_rs: set[tuple[str, str]] = set()
        for k in meta["kernels"]:
            rl = str(k["role"])
            for kn, _decl in k["decls"]:
                if (rl, kn) in seen_rs:
                    continue
                seen_rs.add((rl, kn))
                rs_entries.append(f"    {{{_c_str(rl)}, {_c_str(kn)}}},")
        lines.append(f"static const CgRtRoleSymEntry k_rt_rs_{rid}[{max(1, len(rs_entries))}] = {{")
        lines.extend(rs_entries or ["    {NULL, NULL},"])
        lines.append("};")

        probe_sym = ""
        if r == "r1_turing":
            for k in meta["kernels"]:
                if str(k.get("mode") or "") == "imma_8816_s8":
                    probe_sym = str(k["kernel_name"])
                    break
        rung_refs.append(
            f"    {{{_c_str(r)}, {_c_str(str(meta['anchor_sm']))}, {int(meta['sm_num'])}, "
            f"{int(cap.get('max_smem_per_sm') or 0)}, {int(cap.get('max_warps_per_sm') or 0)}, "
            f"{sup_mask}u, k_rt_mods_{rid}, {len(stems)}, k_rt_roles_{rid}, {len(role_rows)}, "
            f"k_rt_syms_{rid}, {len(sym_entries)}, k_rt_rs_{rid}, {len(rs_entries)}, "
            f"{_c_str(probe_sym) if probe_sym else 'NULL'}}},"
        )

    refs_s = "\n".join(
        rung_refs or ["    {NULL, NULL, 0, 0, 0, 0u, NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL},"]
    )
    return "\n".join(lines), refs_s, len(rung_refs)


def render_cg_runtime_loader_c(
    *,
    emitted_rungs: list[str],
    rung_meta: dict[str, dict[str, Any]],
) -> str:
    """Render `cg_runtime_loader.c` from `templates/runtime/cg_runtime_loader.c.tmpl`."""
    tables_s, refs_s, cnt = _render_rung_tables(emitted_rungs, rung_meta)
    tmpl = (_CUDA_RT_DIR / "cg_runtime_loader.c.tmpl").read_text(encoding="utf-8")
    return (
        tmpl.replace("@@RUNG_TABLES@@", tables_s)
        .replace("@@RUNG_ARR_CAP@@", str(max(1, cnt)))
        .replace("@@RUNG_REFS@@", refs_s)
        .replace("@@RUNG_COUNT@@", str(cnt))
    )

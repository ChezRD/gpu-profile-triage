"""Thin loader for portable C11/C++20 launcher API (`cg_bundle_api.h`) and `cg_launcher.cu`."""
from __future__ import annotations

from .codegen_core import resolve_template_dir

CG_BUNDLE_API_VERSION = 1
_COMMON_RT_DIR = resolve_template_dir("common_runtime")
_CUDA_RT_DIR = resolve_template_dir("runtime", "cuda")


def render_cg_bundle_api_h() -> str:
    """Render portable C11/C++20 launcher, feasibility, workspace, and live GPU profile header."""
    return (_COMMON_RT_DIR / "cg_bundle_api.h").read_text(encoding="utf-8")


def render_cg_launcher_cu(
    *,
    emitted_rungs: list[str],
    rung_meta: dict[str, dict],
    all_roles: list[str],
) -> str:
    """Render portable `extern "C"` CUDA launcher (`common/cg_launcher.cu`) using `dispatch.hpp`."""
    role_rows: list[str] = []
    sym_rows: list[str] = []
    for idx, r in enumerate(emitted_rungs):
        meta = rung_meta[r]
        kw = "#if" if idx == 0 else "#elif"
        role_rows.append(f"{kw} defined({meta['define']})")
        rtabs = meta.get("role_tables") or {}
        for k in meta["kernels"]:
            rl = str(k["role"])
            ru = rl.upper()
            tsha = str((rtabs.get(rl) or {}).get("table_sha256") or "")
            vlist = list((rtabs.get(rl) or {}).get("variants") or [])
            vptr = f"CG_VARIANTS_{ru}" if vlist else "nullptr"
            vcnt = f"CG_VARIANTS_{ru}_COUNT" if vlist else "0"
            role_rows.append(f'        {{"{rl}", "{tsha}", cg_role_spec_{rl}(), {vptr}, {vcnt}}},')

        sym_rows.append(f"{kw} defined({meta['define']})")
        seen_s: set[str] = set()
        var_launch_by_sym: dict[str, tuple[int, int, int, int]] = {}
        for rtab in rtabs.values():
            for v in (rtab.get("variants") or []):
                vsym = str(v.get("symbol") or "")
                ln = v.get("launch") or {}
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
        sorted_vs = sorted(var_launch_by_sym.keys(), key=len, reverse=True)
        for k in meta["kernels"]:
            rl = str(k["role"])
            k_def = (
                int(k.get("threads") or 128),
                int(k.get("min_ctas") or 1),
                int(k.get("max_regs") or 128),
                int(k.get("static_smem_bytes") or 0),
            )
            for kn, _decl in k["decls"]:
                if kn in seen_s:
                    continue
                seen_s.add(kn)
                ltup = var_launch_by_sym.get(kn)
                if ltup is None:
                    ltup = k_def
                    for pfx in sorted_vs:
                        if kn.startswith(pfx + "_"):
                            ltup = var_launch_by_sym[pfx]
                            break
                sym_rows.append(
                    f'        {{"{kn}", "{rl}", reinterpret_cast<const void*>(&{kn}), '
                    f"{ltup[0]}, {ltup[1]}, {ltup[2]}, {ltup[3]}}},"
                )

    tmpl = (_CUDA_RT_DIR / "cg_launcher.cu.tmpl").read_text(encoding="utf-8")
    return (
        tmpl.replace("@@ROLE_TABLE_ROWS@@", "\n".join(role_rows))
        .replace("@@SYM_TABLE_ROWS@@", "\n".join(sym_rows))
        .replace("@@RUNG_COUNT@@", str(len(emitted_rungs)))
        .replace("@@ROLE_COUNT@@", str(len(all_roles)))
    )

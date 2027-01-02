"""Portability checks and parallel deep verification (`hygiene`, `audit`, `sass-verify`, `faial`)."""
from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..codegen_tool import SKILL_DIR, _build_faial_jobs, _isolate_faial_tu
from ..codegen_tool_parts.verify import (
    _compile_cubin_for_audit,
    _expected_sass_methods,
    _resolve_streamk_faial_geom,
)
from .common_render import _CUDA_ARCH_GUARD_RE


def _check_bundle_portability(written_files: list[Path]) -> None:
    """Fail closed on non-exempt `#if __CUDA_ARCH__` guards or leaked absolute skill paths."""
    from ..cuda_ast import mask_cpp
    from ..hygiene_tool import cuda_arch_ifdef_exempt_lines
    skill_str = str(SKILL_DIR)
    for fp in written_files:
        txt = fp.read_text(encoding="utf-8")
        if _CUDA_ARCH_GUARD_RE.search(txt):
            masked_lines = mask_cpp(txt, mask_strings=False).splitlines()
            exempt = cuda_arch_ifdef_exempt_lines(masked_lines)
            for idx, ln in enumerate(masked_lines, 1):
                if _CUDA_ARCH_GUARD_RE.search(ln) and idx not in exempt:
                    raise RuntimeError(f"Generated bundle file `{fp}` contains forbidden `#if __CUDA_ARCH__` guard at line {idx}.")
        if skill_str in txt:
            raise RuntimeError(f"Generated bundle file `{fp}` leaks absolute skill path `{skill_str}`.")


def _run_deep_verify(
    *,
    written_files: list[Path],
    out_dir: Path,
    common_dir: Path,
    rung_meta: dict[str, dict[str, Any]],
    dv_ctx: dict[tuple[str, str], tuple[dict[str, Any], dict[str, dict[str, Any]]]],
    multirung_workers: Callable[..., int],
) -> tuple[bool, dict[str, Any]]:
    """Run hygiene, pure-INT audit, SASS verify, and deduplicated Faial across all bundle TUs."""
    from ..audit_tool import audit_binary_and_sources
    from ..docker_tool import resolve_dynamic_cpu_budget
    from ..faial_tool import run_faial
    from ..hygiene_tool import run_hygiene
    from ..sass_verify import verify_sass_binary

    bundle_srcs = [p for p in written_files if p.suffix in (".cu", ".cuh")]
    hyg = run_hygiene(
        bundle_srcs,
        audit_fn=audit_binary_and_sources,
        check_duplicates=False,
        check_dead_helpers=False,
        check_naming=False,
    )
    hyg_ok = bool(hyg.get("passed"))
    aud_fails: list[str] = []
    aud_checked = 0
    sass_fails: list[str] = []
    sass_checked = 0
    fai_fails: list[str] = []
    fai_checked = 0
    fai_skipped = 0

    with (
        tempfile.TemporaryDirectory(prefix="cg_mr_sass_") as _sdir,
        tempfile.TemporaryDirectory(prefix="cg_mr_fai_") as _fdir,
    ):
        _sass_wd = Path(_sdir)
        _fai_wd = Path(_fdir)
        dv_kernel_items: list[dict[str, Any]] = []
        dv_faial_items: list[dict[str, Any]] = []
        for r, m in rung_meta.items():
            rdir = out_dir / "rungs" / r
            sm_num = int(m.get("sm_num") or 89)
            anchor_sm = str(m.get("anchor_sm") or "sm_89")
            for ke_idx, ke in enumerate(m["kernels"]):
                cu_p = out_dir / ke["path"]
                k_plan, v_cands_by_sym = dv_ctx[(r, ke["role"])]
                rtab_vlist = ((m.get("role_tables") or {}).get(ke["role"]) or {}).get("variants") or []
                sass_methods = _expected_sass_methods(k_plan)
                is_arch_ptx = str(ke.get("op") or "") == "rung_isa" and (
                    sm_num >= 90 or str(ke.get("mode") or "") in ("hmma_884", "imma_8832_s4", "bmma_88128_xor")
                )
                dv_kernel_items.append({
                    "r": r,
                    "ke_idx": ke_idx,
                    "ke": ke,
                    "rdir": rdir,
                    "anchor_sm": anchor_sm,
                    "cu_p": cu_p,
                    "rtab_vlist": rtab_vlist,
                    "sass_methods": sass_methods,
                    "is_arch_ptx": is_arch_ptx,
                })
                if is_arch_ptx:
                    continue
                op_name = str(k_plan["op"])
                is_two_stage = (
                    bool(k_plan.get("split_active"))
                    and not (op_name == "attn_decode" and k_plan.get("quant") == "bmma_1b_screen")
                ) or (op_name == "train_opt" and str(k_plan.get("quant") or "") == "grad_norm_clip")
                cu_src = cu_p.read_text(encoding="utf-8")
                kw_dir = _fai_wd / f"{r}_{ke_idx}"
                kw_dir.mkdir(parents=True, exist_ok=True)
                for v_pos, vr in enumerate(rtab_vlist):
                    v_sym = str(vr["symbol"])
                    v_cand = v_cands_by_sym[v_sym]
                    v_plan = {**k_plan, "kernel_name": v_sym}
                    b_dim = int(v_cand["threads"])
                    f_jobs = _build_faial_jobs(v_plan, is_two_stage, v_cand)
                    for j_idx, (k_flt, fai_params) in enumerate(f_jobs):
                        fai_target = _isolate_faial_tu(
                            cu_src, op_name, v_plan.get("quant"), is_two_stage, k_flt, kw_dir, v_pos * 10 + j_idx, cu_p,
                        )
                        if fai_target != cu_p:
                            iso_txt = fai_target.read_text(encoding="utf-8")
                            iso_txt = iso_txt.replace(
                                '#include "../../common/',
                                f'#include "{common_dir.resolve().as_posix()}/',
                            )
                            for local_inc in ('"primitives.cuh"', '"overrides.cuh"'):
                                iso_txt = iso_txt.replace(
                                    f"#include {local_inc}",
                                    f'#include "{rdir.resolve().as_posix()}/{local_inc.strip(chr(34))}"',
                                )
                            iso_txt = iso_txt.replace(
                                '#include "sections/',
                                f'#include "{rdir.resolve().as_posix()}/sections/',
                            )
                            fai_target.write_text(iso_txt, encoding="utf-8")
                        _streamk_s1 = (
                            v_plan.get("split_k_mode") == "streamk"
                            and k_flt is not None
                            and not k_flt.endswith("_reduce")
                        )
                        fai_grid = str(_resolve_streamk_faial_geom(v_plan, v_cand)[5]) if _streamk_s1 else None
                        dv_faial_items.append({
                            "r": r,
                            "ke_idx": ke_idx,
                            "v_pos": v_pos,
                            "j_idx": j_idx,
                            "v_sym": v_sym,
                            "fai_target": fai_target,
                            "b_dim": b_dim,
                            "fai_grid": fai_grid,
                            "anchor_sm": anchor_sm,
                            "rdir": rdir,
                            "kernel_flt": k_flt or (v_sym if len(rtab_vlist) > 1 else None),
                            "fai_params": fai_params,
                        })

        # Exact in-bundle SHA-256 deduplication for architecture-independent Faial static proofs:
        # expands all local `#include "..."` recursively and normalizes only rung-specific kernel/Policy names.
        _local_inc_re = re.compile(r'^\s*#include\s+"([^"]+)"\s*$', re.MULTILINE)

        def _expand_local_for_faial_key(tu_path: Path, inc_dirs: list[Path], kname: str, v_sym: str) -> str:
            seen_inc_p: set[Path] = set()

            def _walk(p: Path) -> str:
                rp = p.resolve()
                if rp in seen_inc_p:
                    return ""
                seen_inc_p.add(rp)
                src = rp.read_text(encoding="utf-8")

                def _repl(m: re.Match[str]) -> str:
                    rel = m.group(1)
                    for base in (rp.parent, *inc_dirs):
                        cand_p = (base / rel).resolve()
                        if cand_p.is_file():
                            return _walk(cand_p)
                    return m.group(0)

                return _local_inc_re.sub(_repl, src)

            expanded = _walk(tu_path)
            for sym_tok in (f"Policy_{kname}", f"Policy_{v_sym}", v_sym, kname):
                if sym_tok:
                    expanded = expanded.replace(sym_tok, "__CG_CANON__")
            return "\n".join(ln for ln in expanded.splitlines() if not ln.lstrip().startswith("//"))

        faial_key_to_rep_idx: dict[str, int] = {}
        faial_item_key: list[str] = []
        unique_faial_items: list[dict[str, Any]] = []
        for it in dv_faial_items:
            k_name_base = str(rung_meta[it["r"]]["kernels"][it["ke_idx"]]["kernel_name"])
            exp_src = _expand_local_for_faial_key(
                it["fai_target"], [common_dir, it["rdir"]], k_name_base, str(it["v_sym"]),
            )
            kflt_norm = "__CG_CANON__" if it["kernel_flt"] else ""
            raw_key = f"{it['b_dim']}|{it['fai_grid']}|{','.join(it['fai_params'] or [])}|{kflt_norm}|{exp_src}"
            dkey = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
            faial_item_key.append(dkey)
            if dkey not in faial_key_to_rep_idx:
                faial_key_to_rep_idx[dkey] = len(unique_faial_items)
                unique_faial_items.append(it)

        n_dv_workers = multirung_workers(len(dv_kernel_items) + len(unique_faial_items), heavy=True)
        _cur_budget = resolve_dynamic_cpu_budget(default_cap=10)
        if _cur_budget <= 3:
            inner_faial_jobs: int | None = 1
        else:
            inner_faial_jobs = 2 if n_dv_workers > 1 else None

        def _run_dv_audit_sass(item: dict[str, Any]) -> tuple[bool, bool | None, str | None]:
            from ..common import find_nvidia_bin_optional
            from ..verify_cache import (
                build_verify_cache_key,
                cached_nvcc_version,
                hash_cuda_tu_closure,
                read_verify_cache,
                verify_cache_enabled,
                write_verify_cache,
            )

            inc_d = [common_dir, item["rdir"]]
            sass_methods = item["sass_methods"]
            max_regs_v = int(item["ke"].get("max_regs") or 128)
            dv_ckey: str | None = None
            if verify_cache_enabled():
                tu_sha = hash_cuda_tu_closure(item["cu_p"], inc_d)
                if tu_sha is not None:
                    dv_ckey = build_verify_cache_key(
                        "dv_audit_sass",
                        {
                            "tu_sha": tu_sha,
                            "arch": item["anchor_sm"],
                            "max_regs": max_regs_v,
                            "sass_methods": list(sass_methods) if sass_methods is not None else None,
                            "nvcc_ver": cached_nvcc_version(find_nvidia_bin_optional("nvcc")),
                        },
                    )
                    hit = read_verify_cache(dv_ckey)
                    if hit is not None:
                        return bool(hit.get("a_ok")), hit.get("sv_ok"), hit.get("sv_err")

            aud = audit_binary_and_sources(None, [item["cu_p"]], include_dirs=inc_d)
            a_ok = bool(aud.get("pure_int_gate_passed"))
            if sass_methods is None:
                if dv_ckey is not None and a_ok:
                    write_verify_cache(dv_ckey, {"a_ok": True, "sv_ok": None, "sv_err": None})
                return a_ok, None, None
            k_sass_dir = _sass_wd / f"{item['r']}_{item['ke_idx']}"
            k_sass_dir.mkdir(parents=True, exist_ok=True)
            cub_p, cub_err = _compile_cubin_for_audit(
                item["cu_p"],
                arch=item["anchor_sm"],
                max_regs=max_regs_v,
                include_dirs=inc_d,
                work_dir=k_sass_dir,
            )
            if cub_p is None:
                return a_ok, False, f"{item['r']}/{item['ke']['role']}: cubin failed: {cub_err}"
            sv = verify_sass_binary(cub_p, sass_methods)
            sv_ok = bool(sv.get("passed"))
            sv_err = None if sv_ok else f"{item['r']}/{item['ke']['role']}: {'; '.join(str(x)[:100] for x in (sv.get('failures') or [])[:2])}"
            if dv_ckey is not None and a_ok and sv_ok:
                write_verify_cache(dv_ckey, {"a_ok": True, "sv_ok": True, "sv_err": None})
            return a_ok, sv_ok, sv_err

        def _run_dv_faial(item: dict[str, Any]) -> tuple[bool, str | None]:
            fai = run_faial(
                item["fai_target"],
                mode="all",
                block_dim=item["b_dim"],
                grid_dim=item["fai_grid"],
                arch=item["anchor_sm"],
                include_dirs=[common_dir, item["rdir"]],
                kernel=item["kernel_flt"],
                params=item["fai_params"],
                strict_cost=True,
                jobs=inner_faial_jobs,
            )
            ok = bool(fai.get("passed")) and int(fai.get("cost_warning_count") or 0) == 0
            if ok:
                return True, None
            msg = "; ".join(str(x)[:100] for x in (fai.get("failures") or [])[:2]) or "faial failed"
            return False, msg

        if n_dv_workers > 1:
            with ThreadPoolExecutor(max_workers=n_dv_workers) as pool:
                aud_futs = [pool.submit(_run_dv_audit_sass, it) for it in dv_kernel_items]
                fai_futs = [pool.submit(_run_dv_faial, it) for it in unique_faial_items]
                aud_results = [f.result() for f in aud_futs]
                unique_fai_results = [f.result() for f in fai_futs]
        else:
            aud_results = [_run_dv_audit_sass(it) for it in dv_kernel_items]
            unique_fai_results = [_run_dv_faial(it) for it in unique_faial_items]

        fai_unique_executed = len(unique_faial_items)
        fai_dedup_reused = len(dv_faial_items) - fai_unique_executed
        fai_results: list[tuple[bool, str | None]] = []
        for item, dkey in zip(dv_faial_items, faial_item_key, strict=True):
            ok_u, raw_msg = unique_fai_results[faial_key_to_rep_idx[dkey]]
            fai_results.append((ok_u, None if ok_u else f"{item['v_sym']}: {raw_msg}"))

        # Aggregate strictly in deterministic (rung, kernel, variant, stage) order.
        fai_by_kv: dict[tuple[str, int, int], list[tuple[bool, str | None]]] = {}
        for item, res in zip(dv_faial_items, fai_results, strict=True):
            fai_checked += 1
            fai_by_kv.setdefault((item["r"], item["ke_idx"], item["v_pos"]), []).append(res)

        for item, (a_ok, sv_ok, sv_err) in zip(dv_kernel_items, aud_results, strict=True):
            r = item["r"]
            ke_idx = item["ke_idx"]
            ke = item["ke"]
            rtab_vlist = item["rtab_vlist"]
            aud_checked += 1
            ke["audit_passed"] = a_ok
            if not a_ok:
                aud_fails.append(f"{r}/{ke['role']}: pure_int_gate_passed=False")
            for vr in rtab_vlist:
                vr["verification"]["audit_ok"] = a_ok
            if item["sass_methods"] is not None:
                sass_checked += 1
                ke["sass_verify_passed"] = sv_ok
                if sv_err:
                    sass_fails.append(sv_err)
                for vr in rtab_vlist:
                    vr["verification"]["sass_verify_ok"] = sv_ok
            else:
                ke["sass_verify_passed"] = None
            if item["is_arch_ptx"]:
                ke["faial_passed"] = None
                for vr in rtab_vlist:
                    vr["verification"]["faial_ok"] = None
                    vr["verification"]["faial_skip_reason"] = "SKIP_ARCH_PTX"
                fai_skipped += 1
                continue
            k_ok = True
            k_rsns: list[str] = []
            for v_pos, vr in enumerate(rtab_vlist):
                v_ok = True
                for ok_j, rsn_j in fai_by_kv.get((r, ke_idx, v_pos), []):
                    if not ok_j:
                        v_ok = False
                        k_ok = False
                        if rsn_j:
                            k_rsns.append(rsn_j)
                vr["verification"]["faial_ok"] = v_ok
            ke["faial_passed"] = k_ok
            if not k_ok:
                fai_fails.append(f"{r}/{ke['role']}: {'; '.join(k_rsns[:2])}")


    deep_ok = hyg_ok and not aud_fails and not sass_fails and not fai_fails
    deep_verify_summary = {
        "passed": deep_ok,
        "hygiene_passed": hyg_ok,
        "hygiene_violations": [
            f"{v.get('rule')}@{Path(str(v.get('file', ''))).name}:{v.get('line')}"
            for v in (hyg.get("violations") or [])[:10]
            if v.get("severity") == "HIGH"
        ],
        "audit_checked": aud_checked,
        "audit_failures": aud_fails,
        "sass_checked": sass_checked,
        "sass_failures": sass_fails,
        "faial_checked": fai_checked,
        "faial_unique_executed": fai_unique_executed,
        "faial_dedup_reused": fai_dedup_reused,
        "faial_skipped": fai_skipped,
        "faial_failures": fai_fails,
    }
    return deep_ok, deep_verify_summary

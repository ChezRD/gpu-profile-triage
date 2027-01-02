"""Binary (cuobjdump STACK/LOCAL/REG/SASS) + source Pure-INT/dead-code audit orchestrator."""
from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .audit_fp import (
    _parse_smem_byte_wide_annotation,
    _parse_strict_annotation,
    scan_fp_ast,
)
from .audit_sass import audit_sass_binary
from .cuda_ast import parse_cuda_source, prefetch_cuda_asts
from .docker_tool import run_cuobjdump
from .hygiene_scanners_parts.cross_ctx_hazards import _scan_cross_ctx_hazards
from .kb_routing import surface_kb_pairs_for_signals

_FP64_MATH_OK_RE = re.compile(r"\bFP64_MATH_OK\b")
_FP64_MATH_OK_REASONS = frozenset({"horner_rope", "host_ref", "numerics_required"})
_BYTE_LDG_OK_RE = re.compile(r"\bBYTE_LDG_OK\b")
_BYTE_LDG_OK_REASONS = frozenset({"tail_unaligned", "subbyte_scatter", "ablation_regression"})
_MMA_TP_PRAGMA_RE = re.compile(r"^\s*#\s*pragma\s+nv_mma_throughput\b", re.MULTILINE)
_MMA_TP_CHECKED_RE = re.compile(r"\bMMA_THROUGHPUT_CHECKED\b")
_MMA_TP_CHECKED_REASONS = frozenset({"ablation_regression", "ptxas_spill", "occ_cliff", "no_sass_diff"})


def _parse_kernel_tag(
    ctx_lines: list[str],
    tag_name: str,
    tag_re: re.Pattern[str],
    allowed_reasons: frozenset[str],
    example: str,
) -> tuple[bool, dict[str, str] | None, str | None]:
    for raw in reversed(ctx_lines):
        if "//" not in raw and "/*" not in raw:
            continue
        hit = tag_re.search(raw)
        if hit is not None:
            return _parse_strict_annotation(tag_name, raw, hit.end(), allowed_reasons, example)
    return False, None, None

def _is_test_cuda_file(path: Path) -> bool:
    name = path.name.lower()
    return (
        name.startswith(("test_", "bench_"))
        or name.endswith(("_test.cu", "_tests.cu", "_bench.cu", "_test.cuh"))
        or "tests" in [part.lower() for part in path.parts]
    )


def audit_binary_and_sources(
    binary_path: Path | None = None,
    src_dir: Path | list[Path] | None = None,
    ban_regex: str | None = None,
    *,
    run_sync: bool = False,
    run_faial_cost: bool = False,
    sync_arch: str = "sm_89",
    strict_warp: bool = False,
    block_threads: int | None = None,
    include_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    src_paths: list[Path] = []
    if isinstance(src_dir, list):
        src_paths = [Path(p) for p in src_dir]
    elif src_dir is not None:
        src_paths = [Path(src_dir)]
    out: dict[str, Any] = {
        "kind": "audit",
        "generated_at": time.time(),
        "binary": str(binary_path) if binary_path else None,
        "src_dir": (", ".join(str(p) for p in src_paths) if len(src_paths) > 1 else (str(src_paths[0]) if src_paths else None)),
        "src_paths": [],
        "skipped_test_harness_files": [],
        "binary_kernels": [],
        "binary_spills": [],
        "occupancy_warnings": [],
        "sass_pipe_audit": [],
        "imad_wide_hi_warnings": [],
        "mufu_offload_warnings": [],
        "smem_byte_wide_warnings": [],
        "divergent_ldc_warnings": [],
        "half_zero_imma_k32_warnings": [],
        "atom_discard_warnings": [],
        "accidental_fp64_warnings": [],
        "scalar_ldg_stg_warnings": [],
        "scalar_f2i_i2f_warnings": [],
        "mma_throughput_opportunities": [],
        "compiler_name_heuristic_hits": [],
        "verified_smem_byte_wide": [],
        "verified_fp64_math": [],
        "verified_byte_ldg": [],
        "source_fp_buffers": [],
        "source_smem_fp_scratch": [],
        "verified_ozaki_fp32_boundaries": [],
        "verified_fp32_boundaries": [],
        "fp_materialization_errors": [],
        "source_ban_hits": [],
        "dead_global_kernels": [],
        "host_polling_loops": [],
        "cross_ctx_hazards": [],
        "sync_check_results": [],
        "sync_findings": [],
        "faial_sync_results": [],
        "faial_cost_results": [],
        "faial_cost_findings": [],
    }

    elf_max_t_map: dict[str, int] = {}
    elf_req_t_map: dict[str, int] = {}
    if binary_path:
        from .codegen_policy_parts.reg_budget import estimate_occupancy_breakdown
        from .ptxas_tool import (
            _SM_HW_CAPS,
            _analyze_occ_cliff,
            _demangle_symbols,
            _parse_cubin_thread_attrs,
        )

        with ThreadPoolExecutor(max_workers=2) as _cuobj_pool:
            _res_fut = _cuobj_pool.submit(run_cuobjdump, binary_path, ["--dump-resource-usage"])
            _elf_fut = _cuobj_pool.submit(run_cuobjdump, binary_path, ["-elf"])
            res = _res_fut.result()
            er_bin = _elf_fut.result()
        if res.returncode != 0:
            raise RuntimeError(f"cuobjdump failed: {(res.stderr or res.stdout).strip()}")
        if er_bin.returncode == 0 and er_bin.stdout:
            elf_max_t_map, elf_req_t_map = _parse_cubin_thread_attrs(er_bin.stdout)
        cur_func = None
        cur_arch = sync_arch
        for ln in res.stdout.splitlines():
            m_arch = re.search(r"\barch\s*=\s*(sm_\d+[af]?)\b", ln, re.IGNORECASE)
            if m_arch:
                cur_arch = m_arch.group(1).lower()
                continue
            m_fn = re.search(r"Function\s+(\S+):", ln)
            if m_fn:
                cur_func = m_fn.group(1)
                continue
            if cur_func and "REG:" in ln:
                kv = dict(re.findall(r"([A-Z0-9\[\]]+):(\d+)", ln))
                reg_v = int(kv.get("REG", 0))
                shared_v = int(kv.get("SHARED", 0))
                if cur_func in elf_req_t_map:
                    eff_t, t_src = elf_req_t_map[cur_func], "reqntid"
                elif cur_func in elf_max_t_map:
                    eff_t, t_src = elf_max_t_map[cur_func], "launch_bounds"
                elif block_threads is not None and block_threads > 0:
                    eff_t, t_src = int(block_threads), "cli_block_dim"
                else:
                    eff_t, t_src = 128, "default_128"
                try:
                    bd = estimate_occupancy_breakdown(
                        cur_arch, reg_v, shared_v, eff_t, None, fallback_table=_SM_HW_CAPS
                    )
                    occ_cliff = _analyze_occ_cliff(
                        cur_arch, reg_v, shared_v, eff_t, None, int(bd["ctas"]), float(bd["occ_pct"])
                    )
                except ValueError:
                    bd = {
                        "ctas": 0, "warps": 0, "occ_pct": 0.0,
                        "ctas_by_regs": 0, "ctas_by_smem": 0, "limiting_factor": "unknown",
                        "reg_smem_imbalanced": False, "next_tier_regs": None,
                    }
                    occ_cliff = None
                rec = {
                    "symbol": cur_func,
                    "arch": cur_arch,
                    "reg": reg_v,
                    "stack": int(kv.get("STACK", 0)),
                    "local": int(kv.get("LOCAL", 0)),
                    "shared": shared_v,
                    "block_threads": eff_t,
                    "threads_source": t_src,
                    "ctas_per_sm": int(bd["ctas"]),
                    "ctas_by_regs": int(bd["ctas_by_regs"]),
                    "ctas_by_smem": int(bd["ctas_by_smem"]),
                    "warps_per_sm": int(bd["warps"]),
                    "occupancy_pct": float(bd["occ_pct"]),
                    "occ_limiting_factor": str(bd["limiting_factor"]),
                    "occ_cliff": occ_cliff,
                    "reg_smem_imbalanced": bool(bd["reg_smem_imbalanced"]),
                }
                out["binary_kernels"].append(rec)
                if rec["stack"] > 0 or rec["local"] > 0:
                    out["binary_spills"].append(rec)
                if occ_cliff is not None:
                    out["occupancy_warnings"].append({
                        "symbol": cur_func,
                        "arch": cur_arch,
                        "kind": "OCCUPANCY_CLIFF_DROP",
                        "severity": ("HIGH" if (occ_cliff["cur_ctas"] <= 1 or occ_cliff["occ_drop_rel"] >= 0.33) else "MEDIUM"),
                        "reg": reg_v,
                        "shared": shared_v,
                        "block_threads": eff_t,
                        "threads_source": t_src,
                        "ctas_per_sm": int(bd["ctas"]),
                        "ctas_by_regs": int(bd["ctas_by_regs"]),
                        "ctas_by_smem": int(bd["ctas_by_smem"]),
                        "occupancy_pct": float(bd["occ_pct"]),
                        "cliff_reg": occ_cliff["cliff_reg"],
                        "reg_over": occ_cliff["reg_over"],
                        "prev_ctas": occ_cliff["prev_ctas"],
                        "prev_occ_pct": occ_cliff["prev_occ_pct"],
                        "advice": (
                            f"OCCUPANCY_CLIFF_DROP ({reg_v}r>{occ_cliff['cliff_reg']}r [+{occ_cliff['reg_over']}r]: "
                            f"{occ_cliff['prev_ctas']}->{occ_cliff['cur_ctas']} CTA/SM, "
                            f"{occ_cliff['prev_occ_pct']:.1f}%->{occ_cliff['cur_occ_pct']:.1f}%): "
                            "tighten regs at SAME tile (pointer increment / 2-arg __launch_bounds__) — do NOT halve BN or add `#pragma unroll 1` on compute-bound large-M GEMM without ablate."
                        ),
                    })
                elif bd["reg_smem_imbalanced"] and int(bd["ctas_by_regs"]) <= 2 and bd.get("next_tier_regs") is not None:
                    out["occupancy_warnings"].append({
                        "symbol": cur_func,
                        "arch": cur_arch,
                        "kind": "REG_SMEM_IMBALANCE",
                        "severity": "MEDIUM",
                        "reg": reg_v,
                        "shared": shared_v,
                        "block_threads": eff_t,
                        "threads_source": t_src,
                        "ctas_per_sm": int(bd["ctas"]),
                        "ctas_by_regs": int(bd["ctas_by_regs"]),
                        "ctas_by_smem": int(bd["ctas_by_smem"]),
                        "occupancy_pct": float(bd["occ_pct"]),
                        "next_tier_regs": int(bd["next_tier_regs"]),
                        "advice": (
                            f"REG_SMEM_IMBALANCE (ctas_reg={bd['ctas_by_regs']}<ctas_smem={bd['ctas_by_smem']} at {reg_v}r/{shared_v}B, {eff_t}t): "
                            f"try same-tile <={bd['next_tier_regs']}r for {int(bd['ctas_by_regs']) + 1} CTA/SM (e.g. 2-arg __launch_bounds__) or widen tile/stages to use free SMEM; "
                            "verify with ncu + ablate (33.3% / 2 CTA/SM is normal on large-M TC GEMM)."
                        ),
                    })
                elif int(bd["ctas"]) == 1 and reg_v > 0 and t_src != "default_128":
                    out["occupancy_warnings"].append({
                        "symbol": cur_func,
                        "arch": cur_arch,
                        "kind": "SINGLE_CTA_NO_STAGGERING",
                        "severity": "MEDIUM",
                        "reg": reg_v,
                        "shared": shared_v,
                        "block_threads": eff_t,
                        "threads_source": t_src,
                        "ctas_per_sm": 1,
                        "ctas_by_regs": int(bd["ctas_by_regs"]),
                        "ctas_by_smem": int(bd["ctas_by_smem"]),
                        "occupancy_pct": float(bd["occ_pct"]),
                        "advice": (
                            f"SINGLE_CTA_NO_STAGGERING (1 CTA/SM, {bd['occ_pct']:.1f}%, limited by {bd['limiting_factor']} at {reg_v}r/{shared_v}B, {eff_t}t): "
                            "target >=2 CTA/SM for barrier staggering (+27.8% at equal 8w/SM on sm_89) unless intentionally wide 1-CTA with named-barrier/TMA ping-pong."
                        ),
                    })
                cur_func = None
        sass_res = audit_sass_binary(binary_path)
        sass_rows = sass_res["rows"]
        imad_warns = sass_res["imad_wide_hi_warnings"]
        mufu_warns = sass_res["mufu_offload_warnings"]
        smem_bw_warns = sass_res["smem_byte_wide_warnings"]
        div_ldc_warns = sass_res["divergent_ldc_warnings"]
        hz_imma_warns = sass_res["half_zero_imma_k32_warnings"]
        atom_disc_warns = sass_res["atom_discard_warnings"]
        fp64_warns = sass_res["accidental_fp64_warnings"]
        scalar_ls_warns = sass_res["scalar_ldg_stg_warnings"]
        scalar_f2i_warns = sass_res["scalar_f2i_i2f_warnings"]
        name_heur_hits = sass_res.get("compiler_name_heuristic_hits") or []
        all_syms = (
            [r["symbol"] for r in sass_rows]
            + [s["symbol"] for s in out["binary_kernels"]]
            + [w["symbol"] for w in out["occupancy_warnings"]]
        )
        dmap = _demangle_symbols(all_syms)
        for lst in (
            sass_rows, imad_warns, mufu_warns, smem_bw_warns, div_ldc_warns, hz_imma_warns,
            atom_disc_warns, fp64_warns, scalar_ls_warns, scalar_f2i_warns, name_heur_hits,
            out["binary_kernels"], out["binary_spills"], out["occupancy_warnings"],
        ):
            for item in lst:
                item["display_name"] = dmap.get(item["symbol"], item["symbol"])
        out["sass_pipe_audit"] = sass_rows
        out["imad_wide_hi_warnings"] = imad_warns
        out["mufu_offload_warnings"] = mufu_warns
        out["smem_byte_wide_warnings"] = smem_bw_warns
        out["divergent_ldc_warnings"] = div_ldc_warns
        out["half_zero_imma_k32_warnings"] = hz_imma_warns
        out["atom_discard_warnings"] = atom_disc_warns
        out["accidental_fp64_warnings"] = fp64_warns
        out["scalar_ldg_stg_warnings"] = scalar_ls_warns
        out["scalar_f2i_i2f_warnings"] = scalar_f2i_warns
        out["compiler_name_heuristic_hits"] = name_heur_hits

    pragma_mma_globals: set[str] = set()
    checked_mma_globals: set[str] = set()
    if src_paths:
        files_seen: set[Path] = set()
        files: list[Path] = []
        base_dirs: dict[Path, Path] = {}
        extra_caller_dirs: set[Path] = set()
        for sp in src_paths:
            if not sp.exists():
                raise RuntimeError(f"`--src-dir` path not found: `{sp}`")
            if sp.is_file():
                rp = sp.resolve()
                if rp not in files_seen:
                    files_seen.add(rp)
                    files.append(sp)
                    base_dirs[sp] = sp.parent
                if sp.suffix in (".cuh", ".hpp", ".h"):
                    extra_caller_dirs.add(sp.parent)
                for anc in (sp.parent, *sp.parents):
                    if anc.name in ("src", "csrc"):
                        extra_caller_dirs.add(anc)
                        extra_caller_dirs.add(anc.parent)
                        break
            else:
                if sp.name in ("src", "csrc"):
                    extra_caller_dirs.add(sp.parent)
                for p in sorted(sp.rglob("*")):
                    if p.is_file() and p.suffix in (".cu", ".cuh", ".hpp", ".h"):
                        rp = p.resolve()
                        if rp not in files_seen:
                            files_seen.add(rp)
                            files.append(p)
                            base_dirs[p] = sp
        all_texts: dict[Path, str] = {}
        for f in files:
            all_texts[f] = f.read_text(encoding="utf-8", errors="replace")
        has_prod_files = any(not _is_test_cuda_file(f) for f in files)
        prod_files: list[Path] = []
        for f in files:
            if has_prod_files and _is_test_cuda_file(f):
                out["skipped_test_harness_files"].append(str(f.relative_to(base_dirs[f])))
            else:
                prod_files.append(f)
                out["src_paths"].append(str(f.resolve()))
        corpus_chunks = list(all_texts.values())
        extra_cu_loaded = 0
        for cdir in sorted(extra_caller_dirs):
            if not cdir.is_dir():
                continue
            for p in sorted(cdir.glob("*.cu")):
                rp = p.resolve()
                if rp not in files_seen:
                    files_seen.add(rp)
                    extra_cu_loaded += 1
                    corpus_chunks.append(p.read_text(encoding="utf-8", errors="replace"))
        prefetch_cuda_asts(list(all_texts.values()) + corpus_chunks)
        ban_re = re.compile(ban_regex) if ban_regex else None

        seen_fp: set[tuple[str, str]] = set()
        verified_fp32_names: set[tuple[str, str]] = set()
        defined_globals: list[tuple[str, str, int]] = []
        verified_smem_bw_map: dict[str, dict[str, Any]] = {}
        invalid_smem_bw_map: dict[str, str] = {}
        bare_verified_bw: dict[str, dict[str, Any]] = {}
        bare_invalid_bw: dict[str, str] = {}
        opt_maps: dict[str, tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, dict[str, Any]], dict[str, str]]] = {
            "fp64": ({}, {}, {}, {}),
            "byte_ldg": ({}, {}, {}, {}),
        }
        global_base_counts: dict[str, int] = {}
        check_dead_globals = (
            any(sp.is_dir() for sp in src_paths)
            or any(f.suffix in (".cu", ".cpp") for f in files)
            or extra_cu_loaded > 0
        )

        for f in prod_files:
            txt = all_texts[f]
            rel = str(f.relative_to(base_dirs[f]))
            parsed = parse_cuda_source(txt)
            masked_no_str = parsed.masked_no_str
            code_lines = masked_no_str.splitlines()
            raw_lines = txt.splitlines()
            scan_fp_ast(txt, raw_lines, rel, out, seen_fp, verified_fp32_names)
            if ban_re is not None:
                for idx, ln in enumerate(raw_lines, 1):
                    code_ln = code_lines[idx - 1] if idx - 1 < len(code_lines) else ""
                    if code_ln.strip() and ban_re.search(code_ln):
                        out["source_ban_hits"].append({"file": rel, "line": idx, "snippet": ln.strip()[:140]})
            src_lines = raw_lines
            for g in parsed.globals:
                kname = g["name"]
                qname = str(g.get("qual_name") or kname)
                line_no = int(g["line"])
                global_base_counts[kname] = global_base_counts.get(kname, 0) + 1
                if check_dead_globals:
                    defined_globals.append((kname, rel, line_no))
                ctx_lo = max(0, line_no - 9)
                for back_i in range(line_no - 2, ctx_lo - 1, -1):
                    if "}" in src_lines[back_i]:
                        ctx_lo = back_i + 1
                        break
                ctx_hi = min(len(src_lines), line_no + 2)
                if _MMA_TP_PRAGMA_RE.search("\n".join(src_lines[ctx_lo:line_no])):
                    pragma_mma_globals.add(qname)
                    pragma_mma_globals.add(kname)
                h_mt, p_mt, _e_mt = _parse_kernel_tag(
                    src_lines[ctx_lo:ctx_hi],
                    "MMA_THROUGHPUT_CHECKED",
                    _MMA_TP_CHECKED_RE,
                    _MMA_TP_CHECKED_REASONS,
                    "ablation_regression -4.0% on sm_89 2535MHz",
                )
                if h_mt and p_mt is not None:
                    checked_mma_globals.add(qname)
                    checked_mma_globals.add(kname)
                has_bw_tag, parsed_bw, bw_err = _parse_smem_byte_wide_annotation(src_lines[ctx_lo:ctx_hi])
                if has_bw_tag:
                    if parsed_bw is not None:
                        meta_bw = {
                            "file": rel,
                            "line": line_no,
                            "kernel": qname,
                            "reason": parsed_bw["reason"],
                            "proof": parsed_bw["proof"],
                        }
                        verified_smem_bw_map[qname] = meta_bw
                        bare_verified_bw[kname] = meta_bw
                    elif bw_err:
                        err_msg = f"{rel}:{line_no}: {bw_err}"
                        invalid_smem_bw_map[qname] = err_msg
                        bare_invalid_bw[kname] = err_msg
                for opt_k, t_name, t_re, t_reasons, t_ex in (
                    ("fp64", "FP64_MATH_OK", _FP64_MATH_OK_RE, _FP64_MATH_OK_REASONS, "horner deg-10 RoPE 0B stack max_err=1e-12"),
                    ("byte_ldg", "BYTE_LDG_OK", _BYTE_LDG_OK_RE, _BYTE_LDG_OK_REASONS, "tail <=4 elem unaligned slice 0.0% BW impact"),
                ):
                    h_t, p_t, e_t = _parse_kernel_tag(src_lines[ctx_lo:ctx_hi], t_name, t_re, t_reasons, t_ex)
                    if not h_t:
                        continue
                    v_map, inv_map, bv_map, binv_map = opt_maps[opt_k]
                    if p_t is not None:
                        meta_t = {"file": rel, "line": line_no, "kernel": qname, "reason": p_t["reason"], "proof": p_t["proof"]}
                        v_map[qname] = meta_t
                        bv_map[kname] = meta_t
                    elif e_t:
                        msg_t = f"{rel}:{line_no}: {e_t}"
                        inv_map[qname] = msg_t
                        binv_map[kname] = msg_t

        corpus_masked = "\n".join(parse_cuda_source(chunk).masked_no_str for chunk in corpus_chunks)
        for kname, rel, line_no in defined_globals:
            # Count distinct word occurrences across comment/string-masked corpus; <= 1 means defined but never launched/referenced
            hits = len(re.findall(rf"\b{re.escape(kname)}\b", corpus_masked))
            if hits <= 1:
                out["dead_global_kernels"].append({"kernel": kname, "file": rel, "line": line_no})

        if out["smem_byte_wide_warnings"] and (verified_smem_bw_map or invalid_smem_bw_map):
            kept_bw: list[dict[str, Any]] = []
            for w in out["smem_byte_wide_warnings"]:
                dn = str(w.get("display_name") or w.get("symbol") or "").strip()
                qual_head = dn.split("(", 1)[0].split("<", 1)[0].strip()
                qual_k = qual_head.split()[-1] if qual_head else ""
                base_k = qual_k.split("::")[-1].strip()
                meta = verified_smem_bw_map.get(qual_k)
                if meta is None and "::" not in qual_k and global_base_counts.get(base_k, 0) <= 1:
                    meta = bare_verified_bw.get(base_k)
                if meta is not None:
                    out["verified_smem_byte_wide"].append({
                        **w,
                        "file": meta["file"],
                        "line": meta["line"],
                        "reason": meta["reason"],
                        "proof": meta["proof"],
                    })
                else:
                    inv_err = invalid_smem_bw_map.get(qual_k)
                    if inv_err is None and "::" not in qual_k and global_base_counts.get(base_k, 0) <= 1:
                        inv_err = bare_invalid_bw.get(base_k)
                    if inv_err:
                        w["annotation_error"] = inv_err
                        w["advice"] = f"{w['advice']} [ANNOTATION REJECTED: {inv_err}]"
                    kept_bw.append(w)
            out["smem_byte_wide_warnings"] = kept_bw

        for warn_key, ver_key, opt_k in (
            ("accidental_fp64_warnings", "verified_fp64_math", "fp64"),
            ("scalar_ldg_stg_warnings", "verified_byte_ldg", "byte_ldg"),
        ):
            v_map, inv_map, bv_map, binv_map = opt_maps[opt_k]
            if out[warn_key] and (v_map or inv_map):
                kept_rows: list[dict[str, Any]] = []
                for w in out[warn_key]:
                    dn = str(w.get("display_name") or w.get("symbol") or "").strip()
                    qual_head = dn.split("(", 1)[0].split("<", 1)[0].strip()
                    qual_k = qual_head.split()[-1] if qual_head else ""
                    base_k = qual_k.split("::")[-1].strip()
                    meta = v_map.get(qual_k)
                    if meta is None and "::" not in qual_k and global_base_counts.get(base_k, 0) <= 1:
                        meta = bv_map.get(base_k)
                    if meta is not None:
                        out[ver_key].append({**w, "file": meta["file"], "line": meta["line"], "reason": meta["reason"], "proof": meta["proof"]})
                    else:
                        inv_err = inv_map.get(qual_k)
                        if inv_err is None and "::" not in qual_k and global_base_counts.get(base_k, 0) <= 1:
                            inv_err = binv_map.get(base_k)
                        if inv_err:
                            w["annotation_error"] = inv_err
                            w["advice"] = f"{w['advice']} [ANNOTATION REJECTED: {inv_err}]"
                        kept_rows.append(w)
                out[warn_key] = kept_rows

        c_extra_ctx_files: list[Path] = []
        for sp in src_paths:
            if sp.is_dir():
                for cp in sorted(sp.rglob("*.c")):
                    rp = cp.resolve()
                    if rp not in files_seen and not _is_test_cuda_file(cp):
                        c_extra_ctx_files.append(cp)
        ctx_targets = [p for p in files if not _is_test_cuda_file(p)] + c_extra_ctx_files
        if ctx_targets:
            ctx_counts: dict[str, int] = {"cross_ctx_hazards": 0}
            _scan_cross_ctx_hazards(ctx_targets, out["cross_ctx_hazards"], ctx_counts)

    for r in out["sass_pipe_audit"]:
        mma_n = int(r.get("mma_ops") or 0)
        if mma_n < 8:
            continue
        dn = str(r.get("display_name") or r.get("symbol") or "").strip()
        qual_head = dn.split("(", 1)[0].split("<", 1)[0].strip()
        qual_k = qual_head.split()[-1] if qual_head else ""
        base_k = qual_k.split("::")[-1].strip()
        if qual_k in pragma_mma_globals or base_k in pragma_mma_globals:
            continue
        if qual_k in checked_mma_globals or base_k in checked_mma_globals:
            continue
        out["mma_throughput_opportunities"].append({
            "symbol": r["symbol"],
            "display_name": dn,
            "mma_ops": mma_n,
            "imad_ptr_ops": int(r.get("imad_ptr_ops") or 0),
            "advice": (
                f"TC kernel ({mma_n} MMA ops) lacks `#pragma nv_mma_throughput` (CUDA 13.x+, PTX `.pragma \"mma_throughput\"`): "
                "A/B-test guarded pragma with `ptxas-matrix` (0 B spill, same occ) + `ablate` (+3.2%..+11.5% on SwapAB IMMA/IMMA.S4), "
                "or annotate with `// MMA_THROUGHPUT_CHECKED(reason=..., proof=<numeric >=20 chars>)` if already ablated."
            ),
        })

    if (run_sync or run_faial_cost) and src_paths:
        from .faial_tool import _CTA_BARRIER_SOURCE_RE, run_faial
        from .ptxas_tool import _parse_cubin_thread_attrs
        from .sync_tool import _NAMED_BAR_SOURCE_RE, run_sync_check

        eff_bt = block_threads
        if eff_bt is None and binary_path is not None and binary_path.is_file():
            # Reuse ELF thread attributes parsed during binary_path audit (zero extra cuobjdump call).
            vals = list(elf_req_t_map.values()) or list(elf_max_t_map.values())
            if vals:
                unaligned = [v for v in vals if v > 0 and (v % 32) != 0]
                eff_bt = min(unaligned) if unaligned else min(vals)

        cu_targets = [Path(sp) for sp in out["src_paths"] if sp.endswith(".cu")]

        def _audit_one_cu(cu_p: Path) -> dict[str, Any]:
            cu_txt = cu_p.read_text(encoding="utf-8", errors="replace")
            sc_rep: dict[str, Any] | None = None
            fs_rep: dict[str, Any] | None = None
            fc_rep: dict[str, Any] | None = None
            if run_sync and run_faial_cost:
                with ThreadPoolExecutor(max_workers=2) as _cf_pool:
                    f_sc = _cf_pool.submit(
                        run_sync_check, cu_p, arch=sync_arch, include_dirs=include_dirs,
                        strict_warp=strict_warp, block_threads=eff_bt,
                    )
                    f_fc = _cf_pool.submit(
                        run_faial, cu_p, mode="cost", block_dim=(eff_bt or 128),
                        arch=sync_arch, include_dirs=include_dirs, strict_cost=True,
                    )
                    sc_rep = f_sc.result()
                    fc_rep = f_fc.result()
            elif run_sync:
                sc_rep = run_sync_check(
                    cu_p, arch=sync_arch, include_dirs=include_dirs,
                    strict_warp=strict_warp, block_threads=eff_bt,
                )
            elif run_faial_cost:
                fc_rep = run_faial(
                    cu_p, mode="cost", block_dim=(eff_bt or 128),
                    arch=sync_arch, include_dirs=include_dirs, strict_cost=True,
                )
            if sc_rep is not None:
                need_faial_sync = bool(_NAMED_BAR_SOURCE_RE.search(cu_txt)) or (
                    (bool(sc_rep.get("tool_missing")) or bool(sc_rep.get("compile_error")))
                    and bool(_CTA_BARRIER_SOURCE_RE.search(cu_txt))
                )
                if need_faial_sync:
                    fs_rep = run_faial(
                        cu_p, mode="sync", block_dim=(eff_bt or 128),
                        arch=sync_arch, include_dirs=include_dirs,
                    )
            return {"cu_p": cu_p, "cu_txt": cu_txt, "sc_rep": sc_rep, "fs_rep": fs_rep, "fc_rep": fc_rep}

        n_cu_w = min(len(cu_targets), max(1, min(os.cpu_count() or 4, 6)))
        if n_cu_w > 1:
            with ThreadPoolExecutor(max_workers=n_cu_w) as _cu_pool:
                cu_results = list(_cu_pool.map(_audit_one_cu, cu_targets))
        else:
            cu_results = [_audit_one_cu(cu_p) for cu_p in cu_targets]

        for item in cu_results:
            cu_p = item["cu_p"]
            cu_txt = item["cu_txt"]
            sc_rep = item["sc_rep"]
            fs_rep = item["fs_rep"]
            fc_rep = item["fc_rep"]
            if sc_rep is not None:
                out["sync_check_results"].append({
                    "file": str(cu_p),
                    "passed": bool(sc_rep.get("passed")),
                    "cta_barrier_divergence_count": int(sc_rep.get("cta_barrier_divergence_count") or 0),
                    "warp_collective_warning_count": int(sc_rep.get("warp_collective_warning_count") or 0),
                    "compile_error": sc_rep.get("compile_error"),
                })
                for sf in sc_rep.get("findings") or []:
                    out["sync_findings"].append({"source_file": str(cu_p), **sf})
                if fs_rep is not None:
                    out["faial_sync_results"].append({
                        "file": str(cu_p),
                        "passed": bool(fs_rep.get("passed")),
                        "verdict": (fs_rep.get("sync") or {}).get("verdict"),
                        "failures": list(fs_rep.get("failures") or [])[:4],
                    })
                    if not fs_rep.get("passed"):
                        out["sync_findings"].append({
                            "source_file": str(cu_p),
                            "rule": "FAIAL_SYNC_BARRIER_DIV" if not _NAMED_BAR_SOURCE_RE.search(cu_txt) else "FAIAL_SYNC_NAMED_BARRIER",
                            "severity": "HIGH",
                            "function": cu_p.name,
                            "line": 0,
                            "message": "; ".join(fs_rep.get("failures") or ["faial-sync failed"])[:240],
                        })
            if fc_rep is not None:
                bc_r = (fc_rep.get("cost") or {}).get("bc") or {}
                ua_r = (fc_rep.get("cost") or {}).get("ua") or {}
                out["faial_cost_results"].append({
                    "file": str(cu_p),
                    "passed": bool(fc_rep.get("passed")) and int(fc_rep.get("cost_warning_count") or 0) == 0,
                    "bc_verdict": bc_r.get("verdict"),
                    "bc_max": bc_r.get("max_numeric_cost"),
                    "ua_verdict": ua_r.get("verdict"),
                    "ua_max": ua_r.get("max_numeric_cost"),
                    "cost_warnings": list(fc_rep.get("cost_warnings") or [])[:4],
                    "failures": list(fc_rep.get("failures") or [])[:4],
                })
                for cw in (fc_rep.get("cost_warnings") or [])[:6]:
                    out["faial_cost_findings"].append({
                        "source_file": str(cu_p),
                        "severity": "HIGH",
                        "message": str(cw)[:240],
                    })

    sync_high_errs = sum(1 for sf in out["sync_findings"] if sf.get("severity") == "HIGH")
    faial_cost_errs = len(out["faial_cost_findings"])
    cross_ctx_high_errs = sum(1 for h in out["cross_ctx_hazards"] if h.get("severity") == "HIGH")
    pure_int_ok = (
        len(out["fp_materialization_errors"]) == 0
        and len(out["binary_spills"]) == 0
        and len(out["source_ban_hits"]) == 0
        and sync_high_errs == 0
        and faial_cost_errs == 0
        and cross_ctx_high_errs == 0
    )
    out["pure_int_gate_passed"] = pure_int_ok
    out["summary"] = {
        "pure_int_gate_passed": pure_int_ok,
        "binary_kernel_count": len(out["binary_kernels"]),
        "binary_spill_count": len(out["binary_spills"]),
        "max_reg": max((k["reg"] for k in out["binary_kernels"]), default=0),
        "min_occupancy_pct": (
            min((float(k["occupancy_pct"]) for k in out["binary_kernels"] if k.get("ctas_per_sm", 0) > 0), default=None)
        ),
        "occupancy_warning_count": len(out["occupancy_warnings"]),
        "fp_materialization_error_count": len(out["fp_materialization_errors"]),
        "smem_fp_tile_error_count": sum(1 for e in out["fp_materialization_errors"] if e.get("storage") == "shared"),
        "smem_fp_scratch_count": len(out["source_smem_fp_scratch"]),
        "ozaki_fp32_boundary_count": len(out["verified_ozaki_fp32_boundaries"]),
        "fp32_boundary_count": len(out["verified_fp32_boundaries"]),
        "fp_buffer_count": len(out["source_fp_buffers"]),
        "ban_hit_count": len(out["source_ban_hits"]),
        "dead_global_kernel_count": len(out["dead_global_kernels"]),
        "host_polling_count": len(out["host_polling_loops"]),
        "cross_ctx_hazard_count": len(out["cross_ctx_hazards"]),
        "cross_ctx_high_error_count": cross_ctx_high_errs,
        "imad_wide_hi_warning_count": len(out["imad_wide_hi_warnings"]),
        "mufu_offload_warning_count": len(out["mufu_offload_warnings"]),
        "mufu_offload_high_count": sum(1 for w in out["mufu_offload_warnings"] if w.get("severity") == "HIGH"),
        "smem_byte_wide_warning_count": len(out["smem_byte_wide_warnings"]),
        "divergent_ldc_warning_count": len(out["divergent_ldc_warnings"]),
        "half_zero_imma_k32_warning_count": len(out["half_zero_imma_k32_warnings"]),
        "atom_discard_warning_count": len(out["atom_discard_warnings"]),
        "accidental_fp64_warning_count": len(out["accidental_fp64_warnings"]),
        "scalar_ldg_stg_warning_count": len(out["scalar_ldg_stg_warnings"]),
        "scalar_f2i_i2f_warning_count": len(out["scalar_f2i_i2f_warnings"]),
        "mma_throughput_opportunity_count": len(out["mma_throughput_opportunities"]),
        "compiler_name_heuristic_count": len(out["compiler_name_heuristic_hits"]),
        "verified_smem_byte_wide_count": len(out["verified_smem_byte_wide"]),
        "verified_fp64_math_count": len(out["verified_fp64_math"]),
        "verified_byte_ldg_count": len(out["verified_byte_ldg"]),
        "sync_high_error_count": sync_high_errs,
        "faial_cost_warning_count": faial_cost_errs,
        "warning_count": (
            len(out["imad_wide_hi_warnings"])
            + len(out["mufu_offload_warnings"])
            + len(out["smem_byte_wide_warnings"])
            + len(out["divergent_ldc_warnings"])
            + len(out["half_zero_imma_k32_warnings"])
            + len(out["atom_discard_warnings"])
            + len(out["accidental_fp64_warnings"])
            + len(out["scalar_ldg_stg_warnings"])
            + len(out["scalar_f2i_i2f_warnings"])
        ),
    }
    audit_signals: list[str] = []
    if out["binary_spills"]:
        audit_signals.append("AUDIT_SPILL")
    if out["divergent_ldc_warnings"]:
        audit_signals.append("AUDIT_DIVERGENT_LDC")
    if out["half_zero_imma_k32_warnings"]:
        audit_signals.append("AUDIT_HALF_ZERO_IMMA_K32")
    if out["smem_byte_wide_warnings"]:
        audit_signals.append("AUDIT_SMEM_BYTE_WIDE_ACCESS")
    if out["atom_discard_warnings"]:
        audit_signals.append("AUDIT_ATOM_DISCARD_RED")
    if out["accidental_fp64_warnings"]:
        audit_signals.append("AUDIT_ACCIDENTAL_FP64")
    if out["scalar_ldg_stg_warnings"]:
        audit_signals.append("AUDIT_SCALAR_LDG_STG_BYTE")
    if out["scalar_f2i_i2f_warnings"]:
        audit_signals.append("AUDIT_SCALAR_F2I_I2F")
    if out["mufu_offload_warnings"]:
        audit_signals.append("AUDIT_SFU_MUFU_OFFLOAD")
    if out["imad_wide_hi_warnings"]:
        audit_signals.append("AUDIT_IMAD_WIDE_HI")
    if out["fp_materialization_errors"]:
        audit_signals.append("FP_MAT_VIOLATION")
    if out["host_polling_loops"]:
        audit_signals.append("AUDIT_HOST_POLLING_LOOP")
    if out["cross_ctx_hazards"]:
        if cross_ctx_high_errs > 0:
            audit_signals.append("AUDIT_CROSS_CTX_SHARED_STATE")
        if any(h.get("severity") == "MEDIUM" for h in out["cross_ctx_hazards"]):
            audit_signals.append("AUDIT_DEFAULT_STREAM_CROSS_CTX")
        for h in out["cross_ctx_hazards"][:4]:
            r_id = str(h.get("rule") or "")
            if r_id and r_id not in audit_signals:
                audit_signals.append(r_id)
    if out["compiler_name_heuristic_hits"]:
        audit_signals.append("COMPILER_NAME_HEURISTIC_HACK")
    if out["mma_throughput_opportunities"]:
        audit_signals.append("MMA_THROUGHPUT_PRAGMA_OPPORTUNITY")
    if out["occupancy_warnings"]:
        kinds = {str(w.get("kind") or "") for w in out["occupancy_warnings"]}
        if "OCCUPANCY_CLIFF_DROP" in kinds or "SINGLE_CTA_NO_STAGGERING" in kinds:
            audit_signals.append("AUDIT_OCCUPANCY_CLIFF")
        if "REG_SMEM_IMBALANCE" in kinds:
            audit_signals.append("REG_SMEM_IMBALANCE")
    out["kb_guidance"] = surface_kb_pairs_for_signals(audit_signals, max_pairs=6)
    return out



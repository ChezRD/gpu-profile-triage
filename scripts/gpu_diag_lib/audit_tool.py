"""Binary (cuobjdump STACK/LOCAL/REG/SASS) + source Pure-INT/dead-code audit orchestrator."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from .audit_fp import (
    _parse_smem_byte_wide_annotation,
    scan_fp_ast,
)
from .audit_sass import _audit_sass_pipe_cycles
from .docker_tool import run_cuobjdump
from .cuda_ast import parse_cuda_source, prefetch_cuda_asts
from .kb_routing import surface_kb_pairs_for_signals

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
        "sass_pipe_audit": [],
        "imad_wide_hi_warnings": [],
        "mufu_offload_warnings": [],
        "smem_byte_wide_warnings": [],
        "divergent_ldc_warnings": [],
        "half_zero_imma_k32_warnings": [],
        "verified_smem_byte_wide": [],
        "source_fp_buffers": [],
        "source_smem_fp_scratch": [],
        "verified_ozaki_fp32_boundaries": [],
        "verified_fp32_boundaries": [],
        "fp_materialization_errors": [],
        "source_ban_hits": [],
        "dead_global_kernels": [],
        "host_polling_loops": [],
    }

    if binary_path:
        res = run_cuobjdump(binary_path, ["--dump-resource-usage"])
        if res.returncode != 0:
            raise RuntimeError(f"cuobjdump failed: {(res.stderr or res.stdout).strip()}")
        cur_func = None
        for ln in res.stdout.splitlines():
            m_fn = re.search(r"Function\s+(\S+):", ln)
            if m_fn:
                cur_func = m_fn.group(1)
                continue
            if cur_func and "REG:" in ln:
                kv = dict(re.findall(r"([A-Z0-9\[\]]+):(\d+)", ln))
                rec = {
                    "symbol": cur_func,
                    "reg": int(kv.get("REG", 0)),
                    "stack": int(kv.get("STACK", 0)),
                    "local": int(kv.get("LOCAL", 0)),
                    "shared": int(kv.get("SHARED", 0)),
                }
                out["binary_kernels"].append(rec)
                if rec["stack"] > 0 or rec["local"] > 0:
                    out["binary_spills"].append(rec)
                cur_func = None
        sass_rows, imad_warns, mufu_warns, smem_bw_warns, div_ldc_warns, hz_imma_warns = _audit_sass_pipe_cycles(binary_path)
        from .ptxas_tool import _demangle_symbols
        all_syms = [r["symbol"] for r in sass_rows] + [s["symbol"] for s in out["binary_spills"]]
        dmap = _demangle_symbols(all_syms)
        for lst in (sass_rows, imad_warns, mufu_warns, smem_bw_warns, div_ldc_warns, hz_imma_warns, out["binary_spills"]):
            for item in lst:
                item["display_name"] = dmap.get(item["symbol"], item["symbol"])
        out["sass_pipe_audit"] = sass_rows
        out["imad_wide_hi_warnings"] = imad_warns
        out["mufu_offload_warnings"] = mufu_warns
        out["smem_byte_wide_warnings"] = smem_bw_warns
        out["divergent_ldc_warnings"] = div_ldc_warns
        out["half_zero_imma_k32_warnings"] = hz_imma_warns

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

    pure_int_ok = (
        len(out["fp_materialization_errors"]) == 0
        and len(out["binary_spills"]) == 0
        and len(out["source_ban_hits"]) == 0
    )
    out["pure_int_gate_passed"] = pure_int_ok
    out["summary"] = {
        "pure_int_gate_passed": pure_int_ok,
        "binary_kernel_count": len(out["binary_kernels"]),
        "binary_spill_count": len(out["binary_spills"]),
        "max_reg": max((k["reg"] for k in out["binary_kernels"]), default=0),
        "fp_materialization_error_count": len(out["fp_materialization_errors"]),
        "smem_fp_tile_error_count": sum(1 for e in out["fp_materialization_errors"] if e.get("storage") == "shared"),
        "smem_fp_scratch_count": len(out["source_smem_fp_scratch"]),
        "ozaki_fp32_boundary_count": len(out["verified_ozaki_fp32_boundaries"]),
        "fp32_boundary_count": len(out["verified_fp32_boundaries"]),
        "fp_buffer_count": len(out["source_fp_buffers"]),
        "ban_hit_count": len(out["source_ban_hits"]),
        "dead_global_kernel_count": len(out["dead_global_kernels"]),
        "host_polling_count": len(out["host_polling_loops"]),
        "imad_wide_hi_warning_count": len(out["imad_wide_hi_warnings"]),
        "mufu_offload_warning_count": len(out["mufu_offload_warnings"]),
        "mufu_offload_high_count": sum(1 for w in out["mufu_offload_warnings"] if w.get("severity") == "HIGH"),
        "smem_byte_wide_warning_count": len(out["smem_byte_wide_warnings"]),
        "divergent_ldc_warning_count": len(out["divergent_ldc_warnings"]),
        "half_zero_imma_k32_warning_count": len(out["half_zero_imma_k32_warnings"]),
        "verified_smem_byte_wide_count": len(out["verified_smem_byte_wide"]),
        "warning_count": (
            len(out["imad_wide_hi_warnings"])
            + len(out["mufu_offload_warnings"])
            + len(out["smem_byte_wide_warnings"])
            + len(out["divergent_ldc_warnings"])
            + len(out["half_zero_imma_k32_warnings"])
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
    if out["mufu_offload_warnings"]:
        audit_signals.append("AUDIT_SFU_MUFU_OFFLOAD")
    if out["imad_wide_hi_warnings"]:
        audit_signals.append("AUDIT_IMAD_WIDE_HI")
    if out["fp_materialization_errors"]:
        audit_signals.append("FP_MAT_VIOLATION")
    if out["host_polling_loops"]:
        audit_signals.append("AUDIT_HOST_POLLING_LOOP")
    out["kb_guidance"] = surface_kb_pairs_for_signals(audit_signals, max_pairs=5)
    return out



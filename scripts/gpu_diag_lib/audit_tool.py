"""Binary (cuobjdump STACK/LOCAL/REG/SASS) + source Pure-INT/dead-code audit orchestrator."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from .audit_fp import (
    _FP_MAT_REMEDIATION,
    _READONLY_SCALE_NAME_RE,
    _classify_fp_materialization,
    _parse_fp32_boundary_annotation,
    _parse_ozaki_fp32_boundary_annotation,
    _parse_smem_byte_wide_annotation,
    _scan_bitcast_smuggling_line,
    _scan_smem_fp_line,
)
from .audit_sass import _audit_sass_pipe_cycles
from .docker_tool import run_cuobjdump
from .hygiene_lexer import _mask_cpp_comments_only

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
        sass_rows, imad_warns, mufu_warns, smem_bw_warns = _audit_sass_pipe_cycles(binary_path)
        from gpu_diag_lib.ptxas_tool import _demangle_symbols
        all_syms = [r["symbol"] for r in sass_rows] + [s["symbol"] for s in out["binary_spills"]]
        dmap = _demangle_symbols(all_syms)
        for lst in (sass_rows, imad_warns, mufu_warns, smem_bw_warns, out["binary_spills"]):
            for item in lst:
                item["display_name"] = dmap.get(item["symbol"], item["symbol"])
        out["sass_pipe_audit"] = sass_rows
        out["imad_wide_hi_warnings"] = imad_warns
        out["mufu_offload_warnings"] = mufu_warns
        out["smem_byte_wide_warnings"] = smem_bw_warns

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
        corpus = "\n".join(corpus_chunks)

        fp_buf_re = re.compile(r"(?<!const\s)\b(__half|half|float)\s*\*\s*(?:__restrict__\s*)?(d_[A-Za-z0-9_]+)")
        fp_malloc_re = re.compile(r"cudaMalloc\s*\(\s*&?\s*([A-Za-z0-9_.\->]+)\s*,[^;\n]*sizeof\s*\(\s*(__half|half|float)\s*\)")
        global_def_re = re.compile(
            r"__global__"
            r"(?:\s+(?:__launch_bounds__|__maxnreg__|__cluster_dims__)\s*\([^)]*\)|\s+static|\s+inline)*"
            r"\s+void"
            r"(?:\s+(?:__launch_bounds__|__maxnreg__|__cluster_dims__)\s*\([^)]*\))*"
            r"\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<|\()",
            re.S,
        )
        host_poll_re = re.compile(r"\b(?:usleep|nanosleep|sleep_for|sched_yield|this_thread::yield)\s*\(")
        ban_re = re.compile(ban_regex) if ban_regex else None

        seen_fp: set[tuple[str, str]] = set()
        verified_fp32_names: set[tuple[str, str]] = set()
        defined_globals: list[tuple[str, str, int]] = []
        verified_smem_bw_map: dict[str, dict[str, Any]] = {}
        invalid_smem_bw_map: dict[str, str] = {}
        check_dead_globals = (
            any(sp.is_dir() for sp in src_paths)
            or any(f.suffix in (".cu", ".cpp") for f in files)
            or extra_cu_loaded > 0
        )

        for f in prod_files:
            txt = all_texts[f]
            rel = str(f.relative_to(base_dirs[f]))
            code_lines = _mask_cpp_comments_only(txt).splitlines()
            raw_lines = txt.splitlines()
            prev_ln = ""
            for idx, ln in enumerate(raw_lines, 1):
                code_ln = code_lines[idx - 1] if idx - 1 < len(code_lines) else ""
                stripped = ln.strip()
                if not code_ln.strip():
                    prev_ln = ln
                    continue
                for m in fp_buf_re.finditer(code_ln):
                    dtype, bname = m.group(1), m.group(2)
                    key = (rel, bname)
                    if key not in seen_fp:
                        seen_fp.add(key)
                        out["source_fp_buffers"].append({"file": rel, "line": idx, "buffer": bname, "dtype": dtype, "snippet": stripped[:140]})
                        if not _READONLY_SCALE_NAME_RE.search(bname):
                            has_f32_tag, parsed_f32, f32_err = _parse_fp32_boundary_annotation(ln, prev_ln)
                            if dtype == "float" and (parsed_f32 is not None or (rel, bname) in verified_fp32_names):
                                if parsed_f32 is not None:
                                    verified_fp32_names.add((rel, bname))
                                    out["verified_fp32_boundaries"].append({
                                        "file": rel,
                                        "line": idx,
                                        "buffer": bname,
                                        "dtype": dtype,
                                        "reason": parsed_f32["reason"],
                                        "proof": parsed_f32["proof"],
                                        "snippet": stripped[:140],
                                    })
                                continue
                            code, desc, fix = _classify_fp_materialization(bname, stripped)
                            if has_f32_tag:
                                if dtype != "float":
                                    desc = f"{desc} (`FP32_BOUNDARY` is forbidden on half/bf16/double; use int8/int4 or honest float*)"
                                elif f32_err:
                                    desc = f"{desc} ({f32_err})"
                            out["fp_materialization_errors"].append({
                                "error_code": code,
                                "file": rel,
                                "line": idx,
                                "buffer": bname,
                                "dtype": dtype,
                                "description": desc,
                                "math_int_fix": fix,
                                "snippet": stripped[:140],
                            })
                for smg in _scan_bitcast_smuggling_line(code_ln):
                    key = (rel, f"bitcast:{idx}:{smg['buffer']}")
                    if key not in seen_fp:
                        seen_fp.add(key)
                        desc, fix = _FP_MAT_REMEDIATION["FP_BITCAST_STORAGE_SMUGGLING"]
                        out["fp_materialization_errors"].append({
                            "error_code": "FP_BITCAST_STORAGE_SMUGGLING",
                            "file": rel,
                            "line": idx,
                            "buffer": smg["buffer"],
                            "dtype": smg["dtype"],
                            "description": desc,
                            "math_int_fix": fix,
                            "snippet": stripped[:140],
                        })
                for m in fp_malloc_re.finditer(code_ln):
                    bname, dtype = m.group(1), m.group(2)
                    leaf_name = re.split(r"[.\->]+", bname)[-1]
                    key = (rel, f"malloc:{bname}")
                    if key not in seen_fp and not _READONLY_SCALE_NAME_RE.search(bname):
                        seen_fp.add(key)
                        has_f32_tag, parsed_f32, f32_err = _parse_fp32_boundary_annotation(ln, prev_ln)
                        if dtype == "float" and (parsed_f32 is not None or (rel, leaf_name) in verified_fp32_names):
                            if parsed_f32 is not None:
                                verified_fp32_names.add((rel, leaf_name))
                                out["verified_fp32_boundaries"].append({
                                    "file": rel,
                                    "line": idx,
                                    "buffer": f"malloc:{bname}",
                                    "dtype": dtype,
                                    "reason": parsed_f32["reason"],
                                    "proof": parsed_f32["proof"],
                                    "snippet": stripped[:140],
                                })
                                # Clear matching pointer-decl error for the same verified float buffer in this file
                                out["fp_materialization_errors"] = [
                                    e for e in out["fp_materialization_errors"]
                                    if not (
                                        e.get("file") == rel
                                        and e.get("buffer") == leaf_name
                                        and e.get("dtype") == "float"
                                        and e.get("storage") != "shared"
                                    )
                                ]
                            continue
                        code, desc, fix = _classify_fp_materialization(bname, stripped)
                        if has_f32_tag:
                            if dtype != "float":
                                desc = f"{desc} (`FP32_BOUNDARY` is forbidden on half/bf16/double; use int8/int4 or honest float*)"
                            elif f32_err:
                                desc = f"{desc} ({f32_err})"
                        out["fp_materialization_errors"].append({
                            "error_code": code,
                            "file": rel,
                            "line": idx,
                            "buffer": bname,
                            "dtype": dtype,
                            "description": f"{desc} (cudaMalloc sizeof({dtype}))",
                            "math_int_fix": fix,
                            "snippet": stripped[:140],
                        })
                for sm_hit in _scan_smem_fp_line(code_ln):
                    key = (rel, f"smem:{sm_hit['buffer']}")
                    if key in seen_fp:
                        continue
                    seen_fp.add(key)
                    if sm_hit["kind"] == "error":
                        code = str(sm_hit["error_code"])
                        desc, fix = _FP_MAT_REMEDIATION[code]
                        has_tag, parsed_oz, oz_err = _parse_ozaki_fp32_boundary_annotation(ln, prev_ln)
                        if code == "FP_MAT_SMEM_FLOAT_TILE" and not sm_hit.get("is_extern") and parsed_oz is not None:
                            out["verified_ozaki_fp32_boundaries"].append({
                                "file": rel,
                                "line": idx,
                                "buffer": sm_hit["buffer"],
                                "dtype": sm_hit["dtype"],
                                "reason": parsed_oz["reason"],
                                "proof": parsed_oz["proof"],
                                "snippet": stripped[:140],
                            })
                            continue
                        if has_tag:
                            if code != "FP_MAT_SMEM_FLOAT_TILE" or sm_hit.get("is_extern"):
                                desc = f"{desc} (`OZAKI_FP32_BOUNDARY` is forbidden on half/bf16/fp64 or unbounded extern __shared__ float)"
                            elif oz_err:
                                desc = f"{desc} ({oz_err})"
                        out["fp_materialization_errors"].append({
                            "error_code": code,
                            "storage": "shared",
                            "file": rel,
                            "line": idx,
                            "buffer": sm_hit["buffer"],
                            "dtype": sm_hit["dtype"],
                            "description": desc,
                            "math_int_fix": fix,
                            "snippet": stripped[:140],
                        })
                    else:
                        out["source_smem_fp_scratch"].append({
                            "file": rel,
                            "line": idx,
                            "buffer": sm_hit["buffer"],
                            "dtype": sm_hit["dtype"],
                            "snippet": stripped[:140],
                        })
                if ban_re and ban_re.search(code_ln):
                    out["source_ban_hits"].append({"file": rel, "line": idx, "snippet": stripped[:140]})
                if host_poll_re.search(code_ln):
                    out["host_polling_loops"].append({"file": rel, "line": idx, "snippet": stripped[:140]})
                prev_ln = ln
            src_lines = txt.splitlines()
            for m in global_def_re.finditer(txt):
                kname = m.group(1)
                line_no = txt.count("\n", 0, m.start()) + 1
                if check_dead_globals:
                    defined_globals.append((kname, rel, line_no))
                ctx_lo = max(0, line_no - 9)
                ctx_hi = min(len(src_lines), line_no + 2)
                has_bw_tag, parsed_bw, bw_err = _parse_smem_byte_wide_annotation(src_lines[ctx_lo:ctx_hi])
                if has_bw_tag:
                    if parsed_bw is not None:
                        verified_smem_bw_map[kname] = {
                            "file": rel,
                            "line": line_no,
                            "kernel": kname,
                            "reason": parsed_bw["reason"],
                            "proof": parsed_bw["proof"],
                        }
                    elif bw_err:
                        invalid_smem_bw_map[kname] = f"{rel}:{line_no}: {bw_err}"

        for kname, rel, line_no in defined_globals:
            # Count distinct word occurrences across entire src_dir; <= 1 means defined but never launched/referenced
            hits = len(re.findall(rf"\b{re.escape(kname)}\b", corpus))
            if hits <= 1:
                out["dead_global_kernels"].append({"kernel": kname, "file": rel, "line": line_no})

        if out["smem_byte_wide_warnings"] and (verified_smem_bw_map or invalid_smem_bw_map):
            kept_bw: list[dict[str, Any]] = []
            for w in out["smem_byte_wide_warnings"]:
                dn = str(w.get("display_name") or w.get("symbol") or "").strip()
                base_k = dn.split("(", 1)[0].split("<", 1)[0].split("::")[-1].strip()
                if base_k in verified_smem_bw_map:
                    meta = verified_smem_bw_map[base_k]
                    out["verified_smem_byte_wide"].append({
                        **w,
                        "file": meta["file"],
                        "line": meta["line"],
                        "reason": meta["reason"],
                        "proof": meta["proof"],
                    })
                else:
                    if base_k in invalid_smem_bw_map:
                        w["annotation_error"] = invalid_smem_bw_map[base_k]
                        w["advice"] = f"{w['advice']} [ANNOTATION REJECTED: {invalid_smem_bw_map[base_k]}]"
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
        "verified_smem_byte_wide_count": len(out["verified_smem_byte_wide"]),
        "warning_count": len(out["imad_wide_hi_warnings"]) + len(out["mufu_offload_warnings"]) + len(out["smem_byte_wide_warnings"]),
    }
    return out



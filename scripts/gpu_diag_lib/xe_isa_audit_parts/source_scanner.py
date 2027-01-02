"""Intel Xe source-level trap scanner driven by `config/xe/audit_checks.toml` + structural OpenCL/L0 checks."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..config_loader import load_xe_audit_checks_cfg

_AUDIT_CFG = load_xe_audit_checks_cfg()
_OPENCL_XMX_CFG = _AUDIT_CFG.get("opencl_xmx") or {}
_XMX_INT_DTYPES: frozenset[str] = frozenset(str(x) for x in (_OPENCL_XMX_CFG.get("int_dtypes") or ()))
_XMX_XE2_ONLY_DTYPES: frozenset[str] = frozenset(str(x) for x in (_OPENCL_XMX_CFG.get("xe2_only_dtypes") or ()))
_XMX_A_ELEM_BITS: dict[str, int] = {
    str(k): int(v) for k, v in (_OPENCL_XMX_CFG.get("a_elem_bits") or {}).items()
}


def _compile_source_traps() -> list[dict[str, Any]]:
    compiled: list[dict[str, Any]] = []
    for raw in _AUDIT_CFG.get("source_traps") or ():
        flags = re.IGNORECASE if raw.get("line_ignorecase") else 0
        req_flags = re.IGNORECASE if raw.get("file_require_ignorecase") else 0
        req2_flags = re.IGNORECASE if raw.get("file_require_2_ignorecase") else 0
        compiled.append({
            "code": str(raw["code"]),
            "exts": frozenset(str(e) for e in (raw.get("exts") or ())),
            "match_raw_line": bool(raw.get("match_raw_line")),
            "line_re": re.compile(str(raw["line_regex"]), flags),
            "line_req_re": re.compile(str(raw["line_require_regex"])) if raw.get("line_require_regex") else None,
            "line_forbid_substr": tuple(str(s) for s in (raw.get("line_forbid_substr") or ())),
            "file_req_re": re.compile(str(raw["file_require_regex"]), req_flags) if raw.get("file_require_regex") else None,
            "file_req2_re": re.compile(str(raw["file_require_regex_2"]), req2_flags) if raw.get("file_require_regex_2") else None,
            "file_forbid_re": re.compile(str(raw["file_forbid_regex"])) if raw.get("file_forbid_regex") else None,
            "bypass_tag": str(raw["bypass_tag"]) if raw.get("bypass_tag") else None,
            "ctx_win": int(raw.get("context_window_lines") or 0),
            "ctx_forbid_re": re.compile(str(raw["context_forbid_regex"])) if raw.get("context_forbid_regex") else None,
            "advice": str(raw["advice"]),
        })
    return compiled


_COMPILED_SOURCE_TRAPS: list[dict[str, Any]] = _compile_source_traps()


def _scan_opencl_xmx_kernels(rel: str, full_txt: str, xe_src_traps: list[dict[str, Any]]) -> None:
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
        if a_dt in _XMX_INT_DTYPES or b_dt in _XMX_INT_DTYPES:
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
        if reqd_sg == 8 and (a_dt in _XMX_XE2_ONLY_DTYPES or b_dt in _XMX_XE2_ONLY_DTYPES):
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
        a_bits = _XMX_A_ELEM_BITS.get(a_dt)
        k_depth = int(k_depth_s)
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
            type_names = {32: "(u)int*/float*", 16: "(u)short*", 8: "(u)char*"}
            xe_src_traps.append({
                "code": "OPENCL_XMX_A_TYPE_MISMATCH",
                "file": rel,
                "line": line_no,
                "snippet": snip,
                "advice": f"OpenCL XMX `{a_dt}_{b_dt}_k{k_depth}` at SIMD{reqd_sg} requires {type_names[expected_lane_bits]} A-operand ((a_bits*K)/sg={expected_lane_bits} b/lane), but got {type_names[actual_lane_bits]}; mismatched width can compile cleanly yet silently emit dpas=0.",
            })


def _scan_split_barrier_early_return(rel: str, full_txt: str, xe_src_traps: list[dict[str, Any]]) -> None:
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


def scan_xe_sources(
    src_dirs: list[Path] | None,
    *,
    ban_regex: str | None = None,
    target_alchemist: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan SYCL/OpenCL/L0/Vulkan source trees for Intel Xe driver/compiler traps and bans."""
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
            suffix = fp.suffix.lower()
            file_txt = fp.read_text(encoding="utf-8", errors="ignore")
            local_slm_vars = (
                set(re.findall(r"\b__local\b[^;]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[|;|=)", file_txt))
                if suffix in (".cl", ".cuh", ".hpp", ".h")
                else set()
            )
            static_ptrs: dict[str, tuple[int, str]] = {}
            flagged_static_lines: set[int] = set()
            loop_brace_stack: list[int] = []
            pending_loop_brace = False
            brace_depth = 0
            file_lines = file_txt.splitlines()

            active_traps = []
            for tr in _COMPILED_SOURCE_TRAPS:
                if tr["exts"] and suffix not in tr["exts"]:
                    continue
                if tr["file_req_re"] and not tr["file_req_re"].search(file_txt):
                    continue
                if tr["file_req2_re"] and not tr["file_req2_re"].search(file_txt):
                    continue
                if tr["file_forbid_re"] and tr["file_forbid_re"].search(file_txt):
                    continue
                active_traps.append(tr)

            for idx, ln in enumerate(file_lines, start=1):
                code_ln = ln.split("//", 1)[0]
                if suffix in (".cpp", ".hpp", ".h", ".c"):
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

                if suffix in (".cl", ".cuh", ".hpp", ".h") and "ALIGN4_OK" not in ln:
                    for m_uc in re.finditer(r"\bintel_sub_group_block_read_uc(?:2|4|8|16)?\s*\(([^)]+)\)", code_ln):
                        m_off = re.search(r"[+\-]\s*(.+)$", m_uc.group(1).strip())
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
                if target_alchemist and suffix in (".cl", ".comp", ".glsl") and re.search(r"\bdouble\b", ln):
                    fp64_src_hits.append({"file": rel, "line": idx, "snippet": ln.strip()[:140]})

                for tr in active_traps:
                    target_ln = ln if tr["match_raw_line"] else code_ln
                    if not tr["line_re"].search(target_ln):
                        continue
                    if tr["bypass_tag"] and tr["bypass_tag"] in ln:
                        continue
                    if tr["line_req_re"] and not tr["line_req_re"].search(target_ln):
                        continue
                    if tr["line_forbid_substr"] and any(s in target_ln for s in tr["line_forbid_substr"]):
                        continue
                    if tr["ctx_win"] and tr["ctx_forbid_re"]:
                        ctx_win = "\n".join(file_lines[max(0, idx - tr["ctx_win"]) : idx])
                        if tr["ctx_forbid_re"].search(ctx_win):
                            continue
                    xe_src_traps.append({
                        "code": tr["code"],
                        "file": rel,
                        "line": idx,
                        "snippet": ln.strip()[:140],
                        "advice": tr["advice"],
                    })

                if (
                    suffix in (".cl", ".cuh", ".hpp", ".h")
                    and re.search(r"\babs_diff\s*\(", code_ln)
                    and (
                        re.search(r"\bu?char(?:4|8|16)\b", code_ln)
                        or (
                            re.search(r"\bu?char(?:4|8|16)\s+[A-Za-z_]", file_txt)
                            and re.search(r"\bu?char(?:4|8|16)\s+[A-Za-z_0-9]+\s*=\s*abs_diff\s*\(", code_ln)
                        )
                    )
                ):
                    xe_src_traps.append({
                        "code": "OPENCL_ABS_DIFF_UCHAR4_SCALARIZED",
                        "file": rel,
                        "line": idx,
                        "snippet": ln.strip()[:140],
                        "advice": "IGC 26.44 does NOT lower OpenCL abs_diff(uchar4) to hardware sad2: it scalarizes to ~40 instructions (53.15 cyc/SIMD16 = 11.7x slower than native bfe/dp4a); use dp4a or short2 arithmetic instead.",
                    })
                if (
                    local_slm_vars
                    and not re.search(r"\b__local\b", code_ln)
                    and re.search(r"\b(?:float|half|int|uint|short|ushort|char|uchar|void)[248]?\s*\*\s*[A-Za-z_][A-Za-z0-9_]*\s*=", code_ln)
                ):
                    rhs = code_ln.split("=", 1)[1]
                    if any(re.search(rf"\b{re.escape(lv)}\b", rhs) for lv in local_slm_vars):
                        xe_src_traps.append({
                            "code": "OPENCL_GENERIC_PTR_SLM_STRIP",
                            "file": rel,
                            "line": idx,
                            "snippet": ln.strip()[:140],
                            "advice": "Assigning a __local SLM buffer into a generic pointer forces runtime SLM/UGM address-space branching in IGC 26.44 (145 vs 60 insts = 1.92x slower); keep __local address-space qualifiers explicit.",
                        })
                if re.search(r"ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED", ln) or (
                    re.search(r"ze_host_mem_alloc_desc_t", ln) and re.search(r"\b2u?\b", ln) and not re.search(r"\b0u\b|\b1u\b|\b4u\b", ln)
                ):
                    xe_src_traps.append({
                        "code": "HOST_USM_2U_BIAS_UNCACHED",
                        "file": rel,
                        "line": idx,
                        "snippet": ln.strip()[:140],
                        "advice": "On DG2 + xe KMD 7.0 + L0 26.44, touching host USM flags=2u (BIAS_UNCACHED, often mislabeled WC — WC is 4u) even read-only stickily poisons CCS0 11-32x; use flags=0u + ev_both L0 events.",
                    })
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

            if suffix in (".cl", ".cuh", ".hpp", ".h"):
                if "intel_work_group_barrier_arrive" in file_txt:
                    _scan_split_barrier_early_return(rel, file_txt, xe_src_traps)
                if "_matrix_mad_" in file_txt:
                    _scan_opencl_xmx_kernels(rel, file_txt, xe_src_traps)

    return source_ban_hits, host_polling_loops, usm_shared_hits, fp64_src_hits, xe_src_traps

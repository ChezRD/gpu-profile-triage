"""Spill, SMEM alignment/template, DP4A, memory-pool/LDG/pageable, and CUDA Graph hygiene scanner."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .sync_patterns import (
    _ALIGN_32PLUS_RE,
    _CUDA_FREE_SYNC_RE,
    _CUDA_MALLOC_ASYNC_RE,
    _DP4A_SIGNED_OK_RE,
    _DP4A_UNSIGNED_BIAS_RE,
    _EXTERN_SMEM_DECL_RE,
    _FP16_INF_BITWISE_OR_RE,
    _FP16_INF_MASK_OK_RE,
    _FRCP_RN_RE,
    _GRAPH_EXEC_UPDATE_RE,
    _GRAPH_KEY_GUARD_RE,
    _GRAPH_UPDATE_KEYED_OK_RE,
    _IEEE_RCP_OK_RE,
    _LDG_CALL_RE,
    _LDG_MUTABLE_OK_RE,
    _LOOP_START_RE,
    _MALLOC_ASYNC_FREE_OK_RE,
    _MAX_DYN_SMEM_OK_RE,
    _MEMCPY_HOST_RE,
    _NOINLINE_OUTPARAM_2D_RE,
    _OUTPARAM_ACC_OK_RE,
    _PAGEABLE_ALLOC_RE,
    _PAGEABLE_OK_RE,
    _PINNED_ALLOC_RE,
    _SET_MAX_DYN_SMEM_RE,
    _SMEM_LOCAL_OK_RE,
    _SMEM_SHIFT_OK_RE,
    _STATIC_SMEM_DECL_RE,
    _STMT_CHECKED_PREFIX_RE,
    _TPL_HEADER_RE,
    _ZEROCOPY_OK_RE,
)


def _scan_mem_smem_graph_file(
    f: Path,
    orig_lines: list[str],
    parsed: Any,
    masked: str,
    masked_lines: list[str],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    # SPILL-01: `__device__ __noinline__` helper taking mutable 2D accumulator array out-param (forces local stack STL/LDL spills)
    for h in parsed.helpers:
        if h.get("kind") == "fwd_decl":
            continue
        h_hdr = masked[int(h["def_start"]) : int(h["body_start"])]
        if _NOINLINE_OUTPARAM_2D_RE.search(h_hdr):
            ln_no = int(h["line"])
            ctx_h = "\n".join(orig_lines[max(0, ln_no - 3) : min(len(orig_lines), ln_no + 2)])
            if not _OUTPARAM_ACC_OK_RE.search(ctx_h):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SPILL-01_NOINLINE_OUTPARAM_ACC_ARRAY",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": ln_no,
                    "snippet": (
                        f"`__noinline__` helper `{h['name']}` mutates a 2D array out-param (forces `STL`/`LDL` local stack spills) -> "
                        "return a value `struct` (or mark `__forceinline__` / `// OUTPARAM_ACC_OK(reason=...)`)"
                    ),
                })

    # SMEM-01: `__global__` mixing static `__shared__` and `extern __shared__` without >=32B align or `__cvta_generic_to_shared` shift
    for g in parsed.globals:
        g_start = max(0, int(g["line"]) - 1)
        g_end = min(len(masked_lines), int(g["end_line"]))
        g_body = "\n".join(masked_lines[g_start:g_end])
        m_ext = _EXTERN_SMEM_DECL_RE.search(g_body)
        if m_ext and _STATIC_SMEM_DECL_RE.search(g_body):
            ext_decl = m_ext.group(1)
            if not _ALIGN_32PLUS_RE.search(ext_decl) and "__cvta_generic_to_shared" not in g_body:
                g_orig = "\n".join(orig_lines[g_start:g_end])
                if not _SMEM_SHIFT_OK_RE.search(g_orig):
                    ln_no = g_start + g_body[: m_ext.start()].count("\n") + 1
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SMEM-01_STATIC_AND_EXTERN_SMEM_MISALIGN",
                        "severity": "MEDIUM",
                        "file": str(f),
                        "line": ln_no,
                        "snippet": (
                            f"`{g['name']}` mixes static `__shared__` with `extern __shared__` without `>=32B` alignment or "
                            "`smem_shift` (`__cvta_generic_to_shared`) -> can silently shift dynamic SMEM `+16B` off 32B lines "
                            "(use `__align__(128)`, fold static scalars into dynamic struct, or apply `smem_shift`)"
                        ),
                    })

    # SMEM-02: >=2 distinct template instantiations of a __device__ helper with static __shared__ called in one __global__
    tpl_smem_helpers: list[str] = []
    for h in parsed.helpers:
        if h.get("kind") == "fwd_decl":
            continue
        h_hdr = masked[int(h["def_start"]) : int(h["body_start"])]
        h_body = masked[int(h["body_start"]) : int(h["body_end"])]
        if _TPL_HEADER_RE.search(h_hdr) and _STATIC_SMEM_DECL_RE.search(h_body):
            ln_h = int(h["line"])
            ctx_hlp = "\n".join(orig_lines[max(0, ln_h - 3) : min(len(orig_lines), ln_h + 2)])
            if not _SMEM_LOCAL_OK_RE.search(ctx_hlp):
                tpl_smem_helpers.append(str(h["name"]))
    if tpl_smem_helpers:
        helper_call_res = [
            (hn, re.compile(rf"\b{re.escape(hn)}\s*<([^;>{{}}\n]+)>\s*\("))
            for hn in dict.fromkeys(tpl_smem_helpers)
        ]
        for g in parsed.globals:
            g_start = max(0, int(g["line"]) - 1)
            g_end = min(len(masked_lines), int(g["end_line"]))
            g_body = "\n".join(masked_lines[g_start:g_end])
            g_orig = "\n".join(orig_lines[g_start:g_end])
            if _SMEM_LOCAL_OK_RE.search(g_orig):
                continue
            for hn, h_re in helper_call_res:
                insts = {re.sub(r"\s+", "", a) for a in h_re.findall(g_body)}
                if len(insts) >= 2:
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SMEM-02_TEMPLATE_LOCAL_SHARED",
                        "severity": "MEDIUM",
                        "file": str(f),
                        "line": int(g["line"]),
                        "snippet": (
                            f"`{g['name']}` calls {len(insts)} distinct instantiations of `{hn}<...>` declaring static `__shared__` "
                            "(nvcc allocates non-overlapping static SMEM per instantiation: e.g. 6144 B -> 1024 B, 1 -> 2 CTA/SM) -> "
                            "hoist `__shared__` to file scope / pass `extern __shared__` slice (or `// SMEM_LOCAL_OK(reason=...)`)"
                        ),
                    })

    # DP4A-01: signed C++ __dp4a with unsigned-byte bias/extract constants (never flag bare 0x01010101 signed sums)
    if f.suffix in (".cu", ".cuh") and "__dp4a" in masked:
        for md in re.finditer(r"\b__dp4a\s*\(", masked):
            depth = 1
            pos = md.end()
            while pos < len(masked) and depth > 0:
                ch = masked[pos]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                pos += 1
            arg_txt = masked[md.end() : max(md.end(), pos - 1)]
            mb = _DP4A_UNSIGNED_BIAS_RE.search(arg_txt)
            if mb:
                ln_d = masked.count("\n", 0, md.start()) + 1
                ctx_d = "\n".join(orig_lines[max(0, ln_d - 3) : min(len(orig_lines), ln_d + 1)])
                if not _DP4A_SIGNED_OK_RE.search(ctx_d):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "DP4A-01_SIGNED_DP4A_BIAS_EXTRACT",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": ln_d,
                        "snippet": (
                            f"Signed C++ `__dp4a` with unsigned-byte extract/bias constant `{mb.group(0)}` wraps bytes >= 128 "
                            "(57,349/65,536 errs vs unsigned byte sum) -> emit inline PTX `dp4a.u32.u32` / `dp4a.u32.s32` "
                            "(or `// DP4A_SIGNED_OK(reason=...)`)"
                        ),
                    })

    # MEM-02: gating cudaHostAllocMapped zero-copy solely on cudaDevAttrIntegrated
    if "cudaDevAttrIntegrated" in masked and "cudaHostAllocMapped" in masked:
        m_zc = re.search(r"\bcudaHostAllocMapped\b", masked)
        if m_zc:
            ln_z = masked.count("\n", 0, m_zc.start()) + 1
            ctx_z = "\n".join(orig_lines[max(0, ln_z - 4) : min(len(orig_lines), ln_z + 2)])
            if not _ZEROCOPY_OK_RE.search(ctx_z):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "MEM-02_INTEGRATED_ZEROCOPY_GATE",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": ln_z,
                    "snippet": (
                        "`cudaDevAttrIntegrated` paired with `cudaHostAllocMapped` in the same file -> "
                        "blindly enabling zero-copy regresses multi-pass stencils (3.09x on sm_89) and coherent dual-memory superchips (+13.3% on GH200); "
                        "probe multi-pass reuse bandwidth or annotate `// ZEROCOPY_OK(reason=...)`"
                    ),
                })

    # MEM-03: raw synchronous `cudaFree(p)` on a pointer allocated via `cudaMallocAsync` / `cudaMallocFromPoolAsync`
    if "cudaMallocAsync" in masked or "cudaMallocFromPoolAsync" in masked:
        async_ptrs = {m.group(1) for m in _CUDA_MALLOC_ASYNC_RE.finditer(masked) if m.group(1)}
        if async_ptrs:
            for mf in _CUDA_FREE_SYNC_RE.finditer(masked):
                pvar = mf.group(1)
                if pvar not in async_ptrs:
                    continue
                ln_f = masked.count("\n", 0, mf.start()) + 1
                ctx_f = "\n".join(orig_lines[max(0, ln_f - 3) : min(len(orig_lines), ln_f + 1)])
                if _MALLOC_ASYNC_FREE_OK_RE.search(ctx_f):
                    continue
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "MEM-03_CUDAFREE_ON_MALLOC_ASYNC",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": ln_f,
                    "snippet": (
                        f"`cudaFree({pvar})` called on a `cudaMallocAsync` pool pointer -> returns `cudaSuccess` while "
                        f"permanently leaking memory in the async pool; free with `cudaFreeAsync({pvar}, stream)` "
                        "(or `// MALLOC_ASYNC_FREE_OK(reason=...)`)"
                    ),
                })

    # MEM-04: `__ldg(...)` on a mutable (non-const) pointer parameter inside a `__global__` kernel
    if f.suffix in (".cu", ".cuh") and "__ldg" in masked:
        for g in parsed.globals:
            g_start = max(0, int(g["line"]) - 1)
            g_end = min(len(masked_lines), int(g["end_line"]))
            g_text = "\n".join(masked_lines[g_start:g_end])
            if "__ldg" not in g_text:
                continue
            brace_i = g_text.find("{")
            if brace_i < 0:
                continue
            sig_text = g_text[:brace_i]
            lp = sig_text.find("(")
            rp = sig_text.rfind(")")
            if lp < 0 or rp <= lp:
                continue
            params_str = sig_text[lp + 1 : rp]
            # Split top-level comma-separated parameters (ignoring template `<...>`)
            mutable_ptrs: set[str] = set()
            cur_p: list[str] = []
            ang_d = par_d = 0
            for ch in params_str + ",":
                if ch == "<":
                    ang_d += 1
                elif ch == ">" and ang_d > 0:
                    ang_d -= 1
                elif ch == "(":
                    par_d += 1
                elif ch == ")" and par_d > 0:
                    par_d -= 1
                if ch == "," and ang_d == 0 and par_d == 0:
                    p_decl = "".join(cur_p).strip()
                    cur_p = []
                    if "*" not in p_decl:
                        continue
                    eq_i = p_decl.find("=")
                    if eq_i >= 0:
                        p_decl = p_decl[:eq_i].strip()
                    star_i = p_decl.rfind("*")
                    pointee = p_decl[:star_i]
                    tail = p_decl[star_i + 1 :]
                    tail_clean = re.sub(r"\b(?:__restrict__|__restrict|restrict|const|volatile)\b", " ", tail)
                    ids = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", tail_clean)
                    if ids and not re.search(r"\bconst\b", pointee):
                        mutable_ptrs.add(ids[-1])
                else:
                    cur_p.append(ch)
            if not mutable_ptrs:
                continue
            body_text = g_text[brace_i:]
            for m_ldg in _LDG_CALL_RE.finditer(body_text):
                # Extract balanced argument inside `__ldg(...)`
                idx_a = m_ldg.end()
                depth_a = 1
                while idx_a < len(body_text) and depth_a > 0:
                    if body_text[idx_a] == "(":
                        depth_a += 1
                    elif body_text[idx_a] == ")":
                        depth_a -= 1
                    idx_a += 1
                arg_expr = body_text[m_ldg.end() : idx_a - 1]
                hit_ptr = next(
                    (mp for mp in sorted(mutable_ptrs) if re.search(rf"\b{re.escape(mp)}\b", arg_expr)),
                    None,
                )
                if not hit_ptr:
                    continue
                ln_l = g_start + g_text[: brace_i + m_ldg.start()].count("\n") + 1
                ctx_l = "\n".join(orig_lines[max(0, ln_l - 3) : min(len(orig_lines), ln_l + 1)])
                if _LDG_MUTABLE_OK_RE.search(ctx_l):
                    continue
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "MEM-04_LDG_ON_MUTABLE_BUFFER",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": ln_l,
                    "snippet": (
                        f"`__ldg(...)` in `{g.get('name', '<kernel>')}` reads non-`const` pointer parameter `{hit_ptr}` -> "
                        "read-only texture cache is non-coherent with writes during kernel lifetime; use plain load or mark "
                        "`const T* __restrict__` if strictly read-only (or `// LDG_MUTABLE_OK(reason=...)`)"
                    ),
                })

    # MEM-05: unchecked or lowering `cudaFuncAttributeMaxDynamicSharedMemorySize`
    if "cudaFuncAttributeMaxDynamicSharedMemorySize" in masked:
        for ms in _SET_MAX_DYN_SMEM_RE.finditer(masked):
            ln_s = masked.count("\n", 0, ms.start()) + 1
            ctx_s = "\n".join(orig_lines[max(0, ln_s - 4) : min(len(orig_lines), ln_s + 1)])
            if _MAX_DYN_SMEM_OK_RE.search(ctx_s):
                continue
            line_before = masked_lines[ln_s - 1][: ms.start() - (masked.rfind("\n", 0, ms.start()) + 1)]
            is_checked = bool(_STMT_CHECKED_PREFIX_RE.search(line_before)) and "(void)" not in line_before
            win_before = "\n".join(masked_lines[max(0, ln_s - 16) : ln_s])
            has_raise_only = (
                "cudaFuncGetAttributes" in win_before
                and "maxDynamicSharedSizeBytes" in win_before
            )
            if not is_checked or not has_raise_only:
                reasons: list[str] = []
                if not is_checked:
                    reasons.append("unchecked return value")
                if not has_raise_only:
                    reasons.append("missing raise-only `cudaFuncGetAttributes`/`maxDynamicSharedSizeBytes < bytes` guard")
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "MEM-05_MAX_DYN_SMEM_LOWERED_OR_UNCHECKED",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": ln_s,
                    "snippet": (
                        f"`cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` has {' & '.join(reasons)} -> "
                        "attribute is process-wide per kernel instantiation and lowering it fails concurrent/later launches with "
                        "`cudaErrorInvalidValue`; guard with mutex + `cudaFuncGetAttributes` raise-only check and check return code "
                        "(or `// MAX_DYN_SMEM_OK(reason=...)`)"
                    ),
                })

    # MATH-02: bitwise OR of two FP16 bit patterns masked with `0x7c00` causes false Inf (`1.0h | 2.0h == 0x7c00`)
    if "0x7c00" in masked.lower():
        for mo in _FP16_INF_BITWISE_OR_RE.finditer(masked):
            ln_o = masked.count("\n", 0, mo.start()) + 1
            ctx_o = "\n".join(orig_lines[max(0, ln_o - 3) : min(len(orig_lines), ln_o + 1)])
            if _FP16_INF_MASK_OK_RE.search(ctx_o):
                continue
            counts["sync_hazards"] += 1
            violations.append({
                "rule": "MATH-02_FP16_INF_BITWISE_OR",
                "severity": "HIGH",
                "file": str(f),
                "line": ln_o,
                "snippet": (
                    f"`{mo.group(0).strip()}` combines two FP16 values with bitwise `|` before testing `0x7c00` -> "
                    "false-positive `Inf` on finite pairs (`1.0h=0x3c00 | 2.0h=0x4000 == 0x7c00`); test per-lane via "
                    "`__vcmpeq2(packed & 0x7C007C00u, 0x7C007C00u)` or `(((packed & 0x7c007c00u) + 0x04000400u) & 0x80008000u) != 0u` "
                    "(or `// FP16_INF_MASK_OK(reason=...)`)"
                ),
            })

    # GRAPH-01: `cudaGraphExecUpdate` without kernel-kind/topology key guard (silently returns Success on swapped kernel)
    if "cudaGraphExecUpdate" in masked:
        for mg in _GRAPH_EXEC_UPDATE_RE.finditer(masked):
            ln_g = masked.count("\n", 0, mg.start()) + 1
            ctx_g = "\n".join(orig_lines[max(0, ln_g - 4) : min(len(orig_lines), ln_g + 1)])
            if _GRAPH_UPDATE_KEYED_OK_RE.search(ctx_g):
                continue
            line_before_g = masked_lines[ln_g - 1][: mg.start() - (masked.rfind("\n", 0, mg.start()) + 1)]
            checked_g = bool(_STMT_CHECKED_PREFIX_RE.search(line_before_g)) and "(void)" not in line_before_g
            win_g = "\n".join(masked_lines[max(0, ln_g - 25) : ln_g])
            has_key_guard = bool(_GRAPH_KEY_GUARD_RE.search(win_g))
            if not checked_g or not has_key_guard:
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "GRAPH-01_EXEC_UPDATE_UNKEYED",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": ln_g,
                    "snippet": (
                        "`cudaGraphExecUpdate` called without topology/kernel-kind key guard or error check -> "
                        "`cudaGraphExecUpdate` silently returns `cudaSuccess` when a same-topology graph swaps kernel functions; "
                        "key cached `cudaGraphExec_t` by kernel kind/topology and destroy+re-instantiate on mismatch "
                        "(or `// GRAPH_UPDATE_KEYED_OK(reason=...)`)"
                    ),
                })

    # PERF-01: `__frcp_rn(` triggers ptxas slowpath calls (`__cuda_sm20_rcp_rn_ftz_f32_slowpath` on nvcc 13.5)
    if f.suffix in (".cu", ".cuh"):
        for mr in _FRCP_RN_RE.finditer(masked):
            ln_no = masked.count("\n", 0, mr.start()) + 1
            ctx_r = "\n".join(orig_lines[max(0, ln_no - 3) : min(len(orig_lines), ln_no + 1)])
            if _IEEE_RCP_OK_RE.search(ctx_r):
                continue
            counts["sync_hazards"] += 1
            violations.append({
                "rule": "PERF-01_FRCP_RN_SLOWPATH",
                "severity": "MEDIUM",
                "file": str(f),
                "line": ln_no,
                "snippet": (
                    "`__frcp_rn()` emits `CALL.REL.NOINC __cuda_sm20_rcp_rn_ftz_f32_slowpath` on nvcc 13+ -> "
                    "use `rcp.approx.ftz.f32` / `__fdividef(1.0f, x)` / magic-rcp NR (or `// IEEE_RCP_OK(reason=...)`)"
                ),
            })

    # MEM-01: pageable host buffers in cudaMemcpyAsync or in-loop cudaMemcpy H2D/D2H
    pinned_vars = {m.group(1) for m in _PINNED_ALLOC_RE.finditer(masked) if m.group(1)}
    pageable_vars: set[str] = set()
    for mp in _PAGEABLE_ALLOC_RE.finditer(masked):
        vn = mp.group(1) or mp.group(2) or mp.group(3)
        if vn and vn not in pinned_vars:
            pageable_vars.add(vn)
    if pageable_vars:
        for mc in _MEMCPY_HOST_RE.finditer(masked):
            api, dst_e, src_e, kind = mc.group(1), mc.group(2).strip(), mc.group(3).strip(), mc.group(4)
            host_expr = src_e if kind == "cudaMemcpyHostToDevice" else dst_e
            hm = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?:\s*\.data\s*\(\s*\))?", host_expr)
            hvar = hm.group(1) if hm else ""
            if hvar not in pageable_vars:
                continue
            ln_no = masked.count("\n", 0, mc.start()) + 1
            in_loop = any(_LOOP_START_RE.search(masked_lines[k]) for k in range(max(0, ln_no - 6), ln_no))
            if api != "cudaMemcpyAsync" and not in_loop:
                continue
            ctx_m = "\n".join(orig_lines[max(0, ln_no - 3) : min(len(orig_lines), ln_no + 1)])
            if _PAGEABLE_OK_RE.search(ctx_m):
                continue
            counts["sync_hazards"] += 1
            violations.append({
                "rule": "MEM-01_PAGEABLE_MEMCPY",
                "severity": "MEDIUM",
                "file": str(f),
                "line": ln_no,
                "snippet": (
                    f"`{api}` ({kind}) uses pageable host buffer `{hvar}` -> forces hidden CPU staging & implicit sync; "
                    "allocate with `cudaMallocHost`/`cudaHostAlloc` (or `// PAGEABLE_OK(reason=...)`)"
                ),
            })


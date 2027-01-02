"""Tree-sitter AST guards for cross-context, cross-stream, and CUDA-Graph shared mutable state hazards.

Empirical rules derived from live RTX 4060 Ti (sm_89) M1-M4 verification:
  - MEM-06_STATIC_SHARED_MUTABLE_GPU_OR_PINNED_BUF (HIGH)
  - CTX-01_SHORT_LOCK_SHARED_ASYNC_HANDLE          (HIGH)
  - CTX-02_UNGUARDED_GLOBAL_HOST_CACHE             (HIGH)
  - CTX-03_GRAPH_CAPTURE_LEASED_PTR_ALIAS          (HIGH)
  - CTX-04_DEFAULT_STREAM_CROSS_CTX_HAZARD         (MEDIUM)
  - SYNC-18_MAPPED_HOST_GPU_SCOPE_ATOMIC           (HIGH)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..cuda_ast import parse_cuda_source, prefetch_cuda_asts
from ..cuda_ast_parts.types import AssignExpr, CallExpr, ScopeBlock, Tok, VarDecl
from .contracts_and_naming import _is_harness_path

_STATIC_GPU_BUF_OK_RE = re.compile(r"STATIC_GPU_BUF_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_LEASE_HANDOFF_OK_RE = re.compile(r"LEASE_HANDOFF_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SINGLE_THREAD_CACHE_OK_RE = re.compile(r"SINGLE_THREAD_CACHE_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_GRAPH_PTR_OWNED_OK_RE = re.compile(r"GRAPH_PTR_OWNED_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_DEFAULT_STREAM_OK_RE = re.compile(r"DEFAULT_STREAM_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_MAPPED_GPU_SCOPE_OK_RE = re.compile(r"MAPPED_GPU_SCOPE_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")

_THREAD_LOCAL_QUALS = frozenset({"thread_local", "_Thread_local", "__thread"})
_GPU_ALLOC_CALLEES = frozenset({
    "cudaHostAlloc", "cudaMallocHost", "cuMemHostAlloc",
    "cudaHostGetDevicePointer", "cuMemHostGetDevicePointer", "cuMemHostGetDevicePointer_v2",
    "cudaMalloc", "cuMemAlloc", "cuMemAlloc_v2",
    "cudaMallocManaged", "cuMemAllocManaged",
    "cudaMallocAsync", "cudaMallocFromPoolAsync",
})
_MAPPED_ALLOC_CALLEES = frozenset({
    "cudaHostAlloc", "cudaHostGetDevicePointer",
    "cuMemHostAlloc", "cuMemHostGetDevicePointer", "cuMemHostGetDevicePointer_v2",
})
_MUTABLE_HOST_CONTAINERS = (
    "vector", "unordered_map", "map", "unordered_set", "set", "deque", "list", "string",
)
_CONTAINER_MUTATOR_METHODS = frozenset({
    "push_back", "emplace_back", "pop_back", "push_front", "emplace_front", "pop_front",
    "clear", "insert", "emplace", "try_emplace", "insert_or_assign", "erase",
    "resize", "reserve", "assign", "swap", "append",
})
_LOCK_TYPES = ("lock_guard", "unique_lock", "scoped_lock", "shared_lock")
_LOCK_CALLEES = frozenset({
    "pthread_mutex_lock", "pthread_rwlock_wrlock", "pthread_rwlock_rdlock",
    "mtx_lock", "EnterCriticalSection",
})
_UNLOCK_OR_FREE_CALLEES = frozenset({
    "release", "return_slot", "recycle", "unlock", "free", "cudaFree", "cudaFreeHost",
    "cuMemFree", "cuMemFreeHost", "put",
})
_LEASE_ACQUIRE_SUBSTRS = (
    "lease", "borrow", "acquire", "pop_slot", "get_pinned", "get_scratch", "get_overflow",
)
_STREAM_SYNC_CALLEES = frozenset({"cudaStreamSynchronize", "cuStreamSynchronize"})
_BEGIN_CAPTURE_CALLEES = frozenset({
    "cudaStreamBeginCapture", "cuStreamBeginCapture", "cuStreamBeginCapture_v2",
    "cg_runtime_graph_begin_capture",
})
_END_CAPTURE_CALLEES = frozenset({
    "cudaStreamEndCapture", "cuStreamEndCapture", "cg_runtime_graph_end_capture",
})
_GRAPH_LAUNCH_CALLEES = frozenset({
    "cudaGraphLaunch", "cuGraphLaunch", "cg_runtime_graph_launch",
})
_GRAPH_DESTROY_CALLEES = frozenset({
    "cudaGraphExecDestroy", "cuGraphExecDestroy", "cg_runtime_graph_destroy",
})
_EXPLICIT_STREAM_APIS = frozenset({
    "cudaStreamCreate", "cudaStreamCreateWithFlags", "cudaStreamCreateWithPriority",
    "cuStreamCreate", "cuStreamCreateWithPriority",
    "cudaStreamBeginCapture", "cuStreamBeginCapture",
    "cg_runtime_stream_create", "cg_runtime_graph_begin_capture",
})
_DEFAULT_STREAM_SYNC_CALLEES = frozenset({
    "cudaDeviceSynchronize", "cuCtxSynchronize",
    "cuMemcpyHtoD", "cuMemcpyDtoH", "cuMemsetD8", "cuMemsetD32",
    "cudaMemcpy", "cudaMemset", "cg_runtime_memcpy_d2h", "cg_runtime_memcpy_h2d",
    "cg_runtime_memset_zero",
})
_DEVICE_SCOPE_ATOMICS = frozenset({
    "atomicAdd", "atomicSub", "atomicExch", "atomicCAS",
    "atomicMin", "atomicMax", "atomicInc", "atomicDec",
    "atomicAnd", "atomicOr", "atomicXor",
})
_PTX_GPU_SCOPE_RE = re.compile(
    r"\b(?:st\.release\.gpu|ld\.acquire\.gpu|atom(?:\.[a-z0-9_]+)*\.gpu(?:\.[a-z0-9_]+)*|red(?:\.[a-z0-9_]+)*\.gpu)\b"
)
_PTX_SYS_SCOPE_RE = re.compile(
    r"\b(?:st\.release\.sys|ld\.acquire\.sys|atom(?:\.[a-z0-9_]+)*\.sys|membar\.sys|fence(?:\.[a-z0-9_]+)*\.sys)\b"
)
_MAPPED_HINT_NAME_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(?:[A-Za-z0-9]*_)?(?:hdr|header|flag|flags|ov|overflow|mapped|host|ring|consumed_seq|in_tail|out_head|stop_flag|d_ov|d_flag)(?:_[A-Za-z0-9]*)?(?:$|[^A-Za-z0-9])",
    re.IGNORECASE,
)
_NULL_TOKENS = frozenset({"0", "0u", "0U", "0l", "0L", "NULL", "nullptr"})
_RAII_TYPE_RE = re.compile(r"(?:Lease|Guard|Loan|Borrow|Scoped|Handle|Token)\b")


def _ctx_window(lines: list[str], line_no: int, before: int = 3, after: int = 2) -> str:
    lo = max(0, line_no - 1 - before)
    hi = min(len(lines), line_no + after)
    return "\n".join(lines[lo:hi])


def _tail_callee(callee: str) -> str:
    s = callee.strip()
    for sep in ("->", ".", "::"):
        if sep in s:
            s = s.rsplit(sep, 1)[-1]
    return s


def _root_ident(toks: list[Tok]) -> str | None:
    """Extract the root variable identifier from an expression like `&s_flags[dev].d_ov` or `(void**)&ptr`."""
    skip_next = False
    for idx, t in enumerate(toks):
        if skip_next:
            skip_next = False
            continue
        if t.kind != "ID":
            continue
        if t.text in ("reinterpret_cast", "static_cast", "const_cast", "sizeof", "alignof", "void", "char", "int", "uint32_t", "int32_t", "uint64_t", "float"):
            continue
        if idx > 0 and toks[idx - 1].text in (".", "->", "::"):
            continue
        # Skip type name inside C-style cast `(Type**)`
        if idx > 0 and toks[idx - 1].text == "(" and idx + 1 < len(toks) and toks[idx + 1].text in ("*", ")"):
            continue
        return t.text
    return None


def _all_idents(toks: list[Tok]) -> set[str]:
    return {t.text for t in toks if t.kind == "ID"}


def _brace_span_lines(masked_lines: list[str], start_line: int) -> tuple[int, int]:
    """Compute exact 1-based `(start_line, end_line)` for the `{ ... }` block starting on or after `start_line`."""
    n = len(masked_lines)
    depth = 0
    started = False
    for ln_idx in range(max(0, start_line - 1), n):
        line = masked_lines[ln_idx]
        for ch in line:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
                if started and depth <= 0:
                    return (start_line, ln_idx + 1)
    return (start_line, n)


def _walk_scope_items(block: ScopeBlock):
    """Yield `(item, scope_chain)` for all items inside `block`."""
    def _rec(cur: ScopeBlock, chain: tuple[ScopeBlock, ...]):
        for it in cur.items:
            yield it, chain
            if isinstance(it, ScopeBlock):
                yield from _rec(it, (*chain, it))
    yield from _rec(block, (block,))


def _is_mutable_static_or_global(v: VarDecl, scope_kind: str) -> bool:
    if v.is_param or v.is_pointee_const:
        return False
    quals = set(v.storage_quals)
    if quals & (_THREAD_LOCAL_QUALS | {"constexpr", "__shared__", "__constant__", "extern"}):
        return False
    if scope_kind in ("tu", "namespace"):
        return True
    return "static" in quals


def _is_mutable_container(v: VarDecl) -> bool:
    bt = v.base_type.replace(" ", "").split("<", 1)[0]
    return any(bt == c or bt.endswith("::" + c) for c in _MUTABLE_HOST_CONTAINERS)


def _fn_has_mutex_lock(fn_block: ScopeBlock, fn_masked_text: str) -> bool:
    for it, _ in _walk_scope_items(fn_block):
        if isinstance(it, VarDecl):
            bt = it.base_type.replace(" ", "")
            if any(lt in bt for lt in _LOCK_TYPES):
                return True
        elif isinstance(it, CallExpr):
            tc = _tail_callee(it.callee)
            if tc in _LOCK_CALLEES or it.callee.endswith((".lock", "->lock")):
                return True
    return bool(re.search(r"\b(?:lock_guard|unique_lock|scoped_lock|shared_lock|pthread_mutex_lock|mtx_lock)\b", fn_masked_text))


def _fn_is_device_or_global(orig_lines: list[str], fn_line: int) -> bool:
    idx = max(0, min(len(orig_lines) - 1, fn_line - 1))
    parts = [orig_lines[idx]]
    for back in range(1, 4):
        if idx - back < 0:
            break
        prev = orig_lines[idx - back]
        if "}" in prev or ";" in prev:
            break
        parts.append(prev)
    return bool(re.search(r"\b(?:__global__|__device__)\b", "\n".join(reversed(parts))))


def _scan_one_file(
    f: Path,
    txt: str,
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    parsed = parse_cuda_source(txt)
    orig_lines = txt.splitlines()
    masked = parsed.masked_no_str
    masked_lines = masked.splitlines()
    is_harness = _is_harness_path(f)

    # 1. Collect file/namespace-scope mutable variables and all function blocks.
    file_mutable_vars: dict[str, tuple[VarDecl, str]] = {}
    file_device_globals: list[VarDecl] = []
    fn_blocks: list[ScopeBlock] = []

    def _collect_top(blk: ScopeBlock) -> None:
        for it in blk.items:
            if isinstance(it, VarDecl):
                if _is_mutable_static_or_global(it, blk.kind):
                    file_mutable_vars[it.name] = (it, blk.kind)
                quals = set(it.storage_quals)
                if (quals & {"__device__", "__managed__"}) and not it.is_pointee_const and not (quals & {"constexpr", "__constant__", "extern"}):
                    file_device_globals.append(it)
            elif isinstance(it, ScopeBlock):
                if it.kind == "namespace":
                    _collect_top(it)
                elif it.kind == "function":
                    fn_blocks.append(it)
                elif it.kind == "record":
                    for sub in it.items:
                        if isinstance(sub, ScopeBlock) and sub.kind == "function":
                            fn_blocks.append(sub)

    _collect_top(parsed.tu)

    # Track names of static/global vars allocated with GPU/pinned APIs (for MEM-06, CTX-01, CTX-03)
    static_gpu_var_names: set[str] = set()
    mapped_ptr_var_names: set[str] = set()
    tu_has_mapped_host = bool(
        re.search(r"\b(?:cudaHostAllocMapped|CU_MEMHOSTALLOC_DEVICEMAP|cudaHostGetDevicePointer|cuMemHostGetDevicePointer|CgHostGpuRingHeader)\b", masked)
    )
    tu_has_explicit_stream = any(
        isinstance(it, CallExpr) and _tail_callee(it.callee) in _EXPLICIT_STREAM_APIS
        for it, _ in _walk_scope_items(parsed.tu)
    )

    def _emit(rule: str, severity: str, line_no: int, snippet: str) -> None:
        counts["cross_ctx_hazards"] = counts.get("cross_ctx_hazards", 0) + 1
        violations.append({
            "rule": rule,
            "severity": severity,
            "file": str(f),
            "line": line_no,
            "snippet": snippet,
        })

    # MEM-06 Case B: mutable file-scope `__device__` / `__managed__` globals
    for dv in file_device_globals:
        if _STATIC_GPU_BUF_OK_RE.search(_ctx_window(orig_lines, dv.line)):
            continue
        static_gpu_var_names.add(dv.name)
        _emit(
            "MEM-06_STATIC_SHARED_MUTABLE_GPU_OR_PINNED_BUF",
            "HIGH",
            dv.line,
            f"Mutable device global `{dv.name}` (`{' '.join(dv.storage_quals)}`) leaks state across concurrent streams/launches and CUDA Graph replays -> pass caller-owned device buffer per stream/context (or `// STATIC_GPU_BUF_OK(reason=...)`)",
        )

    # Inspect each function
    mem06_emitted: set[tuple[str, int]] = set()
    ctx02_emitted: set[tuple[str, int]] = set()
    for fn in fn_blocks:
        fn_name = fn.name or "<anon>"
        is_dev_fn = _fn_is_device_or_global(orig_lines, fn.line)
        fn_start, fn_end = _brace_span_lines(masked_lines, fn.line)
        fn_masked = "\n".join(masked_lines[max(0, fn_start - 1) : min(len(masked_lines), fn_end)])
        fn_orig = "\n".join(orig_lines[max(0, fn_start - 1) : min(len(orig_lines), fn_end)])
        has_lock = _fn_has_mutex_lock(fn, fn_masked)
        fn_has_stream_sync = False

        # Function-local static mutable vars & local vars
        local_static_vars: dict[str, VarDecl] = {}
        local_all_vars: dict[str, VarDecl] = {}
        calls: list[tuple[CallExpr, tuple[ScopeBlock, ...]]] = []
        assigns: list[tuple[AssignExpr, tuple[ScopeBlock, ...]]] = []

        for it, chain in _walk_scope_items(fn):
            if isinstance(it, VarDecl):
                local_all_vars[it.name] = it
                if _is_mutable_static_or_global(it, "block"):
                    local_static_vars[it.name] = it
            elif isinstance(it, CallExpr):
                calls.append((it, chain))
                if _tail_callee(it.callee) in _STREAM_SYNC_CALLEES:
                    fn_has_stream_sync = True
            elif isinstance(it, AssignExpr):
                assigns.append((it, chain))

        def _is_shared_static(
            name: str | None,
            _local_static: dict[str, VarDecl] = local_static_vars,
            _local_all: dict[str, VarDecl] = local_all_vars,
        ) -> VarDecl | None:
            if not name:
                return None
            if name in _local_static:
                return _local_static[name]
            if name in file_mutable_vars and name not in _local_all:
                return file_mutable_vars[name][0]
            return None

        # Track GPU/pinned allocations targeting static/global vars (MEM-06 Case A) + mapped ptrs
        fn_static_gpu_hits: dict[str, int] = {}
        for call, _chain in calls:
            tc = _tail_callee(call.callee)
            if tc in _MAPPED_ALLOC_CALLEES and call.args:
                r0 = _root_ident(call.args[0])
                if r0:
                    mapped_ptr_var_names.add(r0)
            if tc in _GPU_ALLOC_CALLEES and call.args:
                target_root = _root_ident(call.args[0])
                sv = _is_shared_static(target_root)
                if sv is not None and not _is_mutable_container(sv):
                    static_gpu_var_names.add(sv.name)
                    fn_static_gpu_hits[sv.name] = call.line
                    key = (sv.name, call.line)
                    if key not in mem06_emitted and not _STATIC_GPU_BUF_OK_RE.search(_ctx_window(orig_lines, call.line) + "\n" + _ctx_window(orig_lines, sv.line)):
                        mem06_emitted.add(key)
                        _emit(
                            "MEM-06_STATIC_SHARED_MUTABLE_GPU_OR_PINNED_BUF",
                            "HIGH",
                            call.line,
                            f"`{tc}` initializes shared mutable static/global `{sv.name}` (declared L{sv.line}); concurrent streams/contexts overwrite the same slot -> use per-context/per-stream ownership or RAII free-list lease (or `// STATIC_GPU_BUF_OK(reason=...)`)",
                        )

        # CTX-01: Short-lock lazy-init returning shared mutable static GPU/pinned pointer
        if not is_dev_fn and has_lock and not fn_has_stream_sync and fn_name != "main":
            # Check function return type isn't an RAII lease/guard
            fn_sig_head = "\n".join(orig_lines[max(0, fn.line - 2) : min(len(orig_lines), fn.line + 1)])
            returns_raii = bool(_RAII_TYPE_RE.search(fn_sig_head))
            if not returns_raii:
                out_ptr_params = {p.name for p in fn.params if p.ptr_depth >= 2 or (p.ptr_depth >= 1 and not p.is_pointee_const)}
                escaped_static: tuple[str, int] | None = None
                # Out-parameter write `*out_d = s_flags[dev].d_ov`
                for asg, _ in assigns:
                    lhs_ids = _all_idents(asg.lhs_tokens)
                    rhs_root = _root_ident(asg.rhs_tokens)
                    if (lhs_ids & out_ptr_params) and rhs_root in (set(fn_static_gpu_hits) | static_gpu_var_names):
                        escaped_static = (rhs_root, asg.line)
                        break
                # Direct `return s_ptr;` / `return &s_flags[dev];`
                if escaped_static is None:
                    for ln_off, ln_txt in enumerate(masked_lines[max(0, fn_start - 1) : min(len(masked_lines), fn_end)], start=max(1, fn_start)):
                        m_ret = re.search(r"\breturn\s+([^;]+);", ln_txt)
                        if m_ret:
                            ret_ids = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", m_ret.group(1)))
                            hit_names = ret_ids & (set(fn_static_gpu_hits) | static_gpu_var_names)
                            if hit_names:
                                escaped_static = (min(hit_names), ln_off)
                                break
                if escaped_static is not None:
                    sname, eline = escaped_static
                    if not _LEASE_HANDOFF_OK_RE.search(_ctx_window(orig_lines, eline) + "\n" + _ctx_window(orig_lines, fn.line)):
                        _emit(
                            "CTX-01_SHORT_LOCK_SHARED_ASYNC_HANDLE",
                            "HIGH",
                            eline,
                            f"`{fn_name}` releases its mutex on return while handing out shared static GPU/pinned handle `{sname}` before async stream completion -> return a distinct RAII lease or per-context slot (or `// LEASE_HANDOFF_OK(reason=...)`)",
                        )

        # CTX-02: Unguarded global/static mutable host container cache mutated without mutex
        if not is_dev_fn and not has_lock and fn_name != "main" and not is_harness:
            # Method mutations: g_cached_winners.push_back(...) / .clear() / ...
            for call, _ in calls:
                if "." in call.callee or "->" in call.callee:
                    parts = re.split(r"\.|->", call.callee)
                    if len(parts) >= 2 and parts[-1] in _CONTAINER_MUTATOR_METHODS:
                        base_name = parts[0].strip()
                        sv = _is_shared_static(base_name)
                        if sv is not None and _is_mutable_container(sv):
                            key = (sv.name, call.line)
                            if key not in ctx02_emitted and not _SINGLE_THREAD_CACHE_OK_RE.search(_ctx_window(orig_lines, call.line) + "\n" + _ctx_window(orig_lines, sv.line)):
                                ctx02_emitted.add(key)
                                _emit(
                                    "CTX-02_UNGUARDED_GLOBAL_HOST_CACHE",
                                    "HIGH",
                                    call.line,
                                    f"Unguarded mutation `{call.callee}(...)` on process-wide static container `{sv.name}` (declared L{sv.line}) inside `{fn_name}` -> guard with mutex/per-context cache (or `// SINGLE_THREAD_CACHE_OK(reason=...)`)",
                                )
            # Subscript/direct assignment mutations: g_cache[k] = ...
            for asg, _ in assigns:
                rname = _root_ident(asg.lhs_tokens)
                sv = _is_shared_static(rname)
                if sv is not None and _is_mutable_container(sv):
                    key = (sv.name, asg.line)
                    if key not in ctx02_emitted and not _SINGLE_THREAD_CACHE_OK_RE.search(_ctx_window(orig_lines, asg.line) + "\n" + _ctx_window(orig_lines, sv.line)):
                        ctx02_emitted.add(key)
                        _emit(
                            "CTX-02_UNGUARDED_GLOBAL_HOST_CACHE",
                            "HIGH",
                            asg.line,
                            f"Unguarded write to process-wide static container `{sv.name}` (declared L{sv.line}) inside `{fn_name}` -> guard with mutex/per-context cache (or `// SINGLE_THREAD_CACHE_OK(reason=...)`)",
                        )

        # CTX-03: CUDA Graph capture embedding a leased/short-lived or shared-static pointer
        if not is_dev_fn:
            cap_begins = [c.line for c, _ in calls if _tail_callee(c.callee) in _BEGIN_CAPTURE_CALLEES]
            cap_ends = [c.line for c, _ in calls if _tail_callee(c.callee) in _END_CAPTURE_CALLEES]
            if cap_begins and cap_ends:
                cap_ranges: list[tuple[int, int]] = []
                for b_ln in cap_begins:
                    after = [e_ln for e_ln in cap_ends if e_ln >= b_ln]
                    if after:
                        cap_ranges.append((b_ln, after[0]))
                graph_use_lines = [
                    c.line for c, _ in calls
                    if _tail_callee(c.callee) in (_GRAPH_LAUNCH_CALLEES | _GRAPH_DESTROY_CALLEES)
                ]
                for ln_off, ln_txt in enumerate(masked_lines[max(0, fn_start - 1) : min(len(masked_lines), fn_end)], start=max(1, fn_start)):
                    if re.search(r"\b(?:cudaGraphLaunch|cuGraphLaunch|cudaGraphExecDestroy|cuGraphExecDestroy|cg_runtime_graph_launch|cg_runtime_graph_destroy)\s*\(", ln_txt):
                        graph_use_lines.append(ln_off)
                latest_graph_use = max(graph_use_lines) if graph_use_lines else 0

                # Find variables whose lifetime ends before `latest_graph_use` or comes from a lease helper
                short_lived_leases: dict[str, tuple[int, int, str]] = {}
                for it, chain in _walk_scope_items(fn):
                    if not isinstance(it, VarDecl):
                        continue
                    init_str = " ".join(t.text for t in it.init_tokens)
                    is_lease_init = any(sub in init_str.lower() for sub in _LEASE_ACQUIRE_SUBSTRS) or bool(_RAII_TYPE_RE.search(it.base_type))
                    # Check if declared in a nested block that closes BEFORE latest_graph_use (or inside capture)
                    blk_end = fn_end
                    if len(chain) >= 2 and chain[-1].kind == "block":
                        _, blk_end = _brace_span_lines(masked_lines, chain[-1].line)
                    if is_lease_init and (blk_end < latest_graph_use or any(b <= it.line <= e and blk_end <= e + 2 for b, e in cap_ranges)):
                        short_lived_leases[it.name] = (it.line, blk_end, "scoped lease/pool slot")
                    elif len(chain) >= 2 and chain[-1].kind == "block" and blk_end < latest_graph_use:
                        # Also catch out-param lease calls inside nested block: `get_pinned(&h, &d)`
                        for c, _ in calls:
                            if (
                                chain[-1].line <= c.line <= blk_end
                                and any(sub in _tail_callee(c.callee).lower() for sub in _LEASE_ACQUIRE_SUBSTRS)
                                and any(it.name in _all_idents(arg) for arg in c.args)
                            ):
                                short_lived_leases[it.name] = (it.line, blk_end, f"lease from `{c.callee}`")
                # Also catch explicit release/return_slot/free calls before latest_graph_use
                for c, _ in calls:
                    tc = _tail_callee(c.callee).lower()
                    if tc in _UNLOCK_OR_FREE_CALLEES and latest_graph_use > c.line:
                        if "." in c.callee or "->" in c.callee:
                            obj = re.split(r"\.|->", c.callee)[0].strip()
                            if obj:
                                short_lived_leases[obj] = (c.line, c.line, f"released via `{c.callee}` before graph replay")
                        elif c.args:
                            r0 = _root_ident(c.args[0])
                            if r0:
                                short_lived_leases[r0] = (c.line, c.line, f"released via `{c.callee}` before graph replay")

                # Propagate pointer aliases derived from a short-lived lease inside the same block:
                # e.g. `d_ptr = lease.slot.d_ptr;` valid only for `[lease_decl_line, lease_blk_end]`
                alias_leases: list[tuple[str, int, int, str]] = [
                    (nm, dln, eln, rsn) for nm, (dln, eln, rsn) in short_lived_leases.items()
                ]
                for asg, _ in assigns:
                    rhs_ids = _all_idents(asg.rhs_tokens)
                    lhs_root = _root_ident(asg.lhs_tokens)
                    if not lhs_root:
                        continue
                    for lnm, (dln, eln, rsn) in list(short_lived_leases.items()):
                        if lnm in rhs_ids and dln <= asg.line <= eln:
                            alias_leases.append((lhs_root, asg.line, eln, f"alias of `{lnm}` ({rsn})"))
                            break

                # Inspect launches inside each capture range
                for b_ln, e_ln in cap_ranges:
                    launch_lines: list[tuple[int, str]] = []
                    for lch in parsed.launches:
                        ll = int(lch.get("line") or 0)
                        if b_ln <= ll <= e_ln:
                            snippet_txt = "\n".join(masked_lines[max(0, ll - 1) : min(len(masked_lines), ll + 2)])
                            launch_lines.append((ll, snippet_txt))
                    for c, _ in calls:
                        if b_ln <= c.line <= e_ln and _tail_callee(c.callee) in ("cuLaunchKernel", "cudaLaunchKernel", "cg_runtime_launch_role"):
                            snippet_txt = "\n".join(masked_lines[max(0, c.line - 1) : min(len(masked_lines), c.line + 2)])
                            launch_lines.append((c.line, snippet_txt))
                    for ll, ltxt in launch_lines:
                        ids_in_launch = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", ltxt))
                        hit_lease = False
                        for lname, dln, eln, reason in alias_leases:
                            if lname in ids_in_launch and dln <= ll <= eln and not _GRAPH_PTR_OWNED_OK_RE.search(_ctx_window(orig_lines, ll)):
                                _emit(
                                    "CTX-03_GRAPH_CAPTURE_LEASED_PTR_ALIAS",
                                    "HIGH",
                                    ll,
                                    f"CUDA Graph capture (L{b_ln}-L{e_ln}) embeds `{lname}` ({reason}) whose lease/lifetime ends before graph replay/destroy -> bind a graph-owned buffer for the full `CUgraphExec` lifetime (or `// GRAPH_PTR_OWNED_OK(reason=...)`)",
                                )
                                hit_lease = True
                                break
                        if not hit_lease:
                            for sname in sorted(static_gpu_var_names):
                                if sname in ids_in_launch and not _GRAPH_PTR_OWNED_OK_RE.search(_ctx_window(orig_lines, ll)):
                                    _emit(
                                        "CTX-03_GRAPH_CAPTURE_LEASED_PTR_ALIAS",
                                        "HIGH",
                                        ll,
                                        f"CUDA Graph capture (L{b_ln}-L{e_ln}) embeds shared static GPU/pinned buffer `{sname}` -> concurrent graph replays alias the same address; allocate graph-owned storage (or `// GRAPH_PTR_OWNED_OK(reason=...)`)",
                                    )
                                    break

        # CTX-04: Default stream (0/NULL) sync or blocking copy in runtime/library code with explicit streams
        if not is_dev_fn and not is_harness and fn_name != "main":
            fn_has_stream_param = any("stream" in p.name.lower() or "stream" in p.base_type.lower() for p in fn.params)
            if tu_has_explicit_stream or fn_has_stream_param:
                for c, _ in calls:
                    tc = _tail_callee(c.callee)
                    is_bad_def = False
                    if tc in _STREAM_SYNC_CALLEES and c.args:
                        a0 = [t.text for t in c.args[0] if t.kind in ("ID", "NUM")]
                        if len(a0) == 1 and a0[0] in _NULL_TOKENS:
                            is_bad_def = True
                    elif tc in _DEFAULT_STREAM_SYNC_CALLEES:
                        # Exempt explicit `stream != NULL ? cuStreamSynchronize(stream) : cuCtxSynchronize()` fallback
                        line_txt = masked_lines[c.line - 1] if 0 < c.line <= len(masked_lines) else ""
                        if (
                            (tc == "cuCtxSynchronize" and re.search(r"\bstream\s*(?:!=|==)\s*(?:NULL|nullptr|0)\b", line_txt))
                            or (tc in ("cg_runtime_memcpy_d2h", "cg_runtime_memcpy_h2d", "cg_runtime_memset_zero") and not fn_has_stream_param)
                        ):
                            is_bad_def = False
                        else:
                            is_bad_def = True
                    if is_bad_def and not _DEFAULT_STREAM_OK_RE.search(_ctx_window(orig_lines, c.line)):
                        _emit(
                            "CTX-04_DEFAULT_STREAM_CROSS_CTX_HAZARD",
                            "MEDIUM",
                            c.line,
                            f"Default-stream/blocking `{c.callee}` inside stream-aware runtime function `{fn_name}` serializes legacy streams and invalidates concurrent CUDA Graph capture (`rc=900/901`) -> use a dedicated `cudaStreamNonBlocking` / `CU_STREAM_NON_BLOCKING` stream + `*Async` API (or `// DEFAULT_STREAM_OK(reason=...)`)",
                        )

        # SYNC-18: `.gpu`-scope PTX store/atomic or device-scope atomic on host-mapped pointer without `.sys`
        if is_dev_fn and tu_has_mapped_host:
            fn_has_sys_fence = bool(
                re.search(r"\b(?:__threadfence_system|atomic\w+_system)\b", fn_masked)
                or any(_PTX_SYS_SCOPE_RE.search(str(a.get("template") or "")) for a in parsed.asms if fn_start <= int(a.get("line") or 0) <= fn_end)
            )
            if not fn_has_sys_fence:
                # 1. Inline PTX `.gpu` release/acquire/atomic on mapped-looking pointer operand
                for asm_node in parsed.asms:
                    aln = int(asm_node.get("line") or 0)
                    if not (fn_start <= aln <= fn_end):
                        continue
                    tpl = str(asm_node.get("template") or "")
                    m_gpu = _PTX_GPU_SCOPE_RE.search(tpl)
                    if not m_gpu:
                        continue
                    op_text = f"{asm_node.get('outputs') or ''} {asm_node.get('inputs') or ''}"
                    if _MAPPED_HINT_NAME_RE.search(op_text) and not _MAPPED_GPU_SCOPE_OK_RE.search(_ctx_window(orig_lines, aln)):
                        _emit(
                            "SYNC-18_MAPPED_HOST_GPU_SCOPE_ATOMIC",
                            "HIGH",
                            aln,
                            f"GPU-scope PTX `{m_gpu.group(0)}` operates on host-mapped pointer (`{op_text.strip()[:60]}`) without `.sys` scope / `__threadfence_system()` -> lowers to `STG.E.STRONG.GPU` (no PCIe flush to host CPU); use `.sys` scope + `__threadfence_system()` (or `// MAPPED_GPU_SCOPE_OK(reason=...)`)",
                        )
                # 2. Device-scope `atomicAdd`/`atomicExch`/`atomicCAS` on mapped-hint param without `_system` / `__threadfence_system()`
                for c, _ in calls:
                    tc = _tail_callee(c.callee)
                    if tc in _DEVICE_SCOPE_ATOMICS and c.args:
                        arg0_str = " ".join(t.text for t in c.args[0])
                        r0 = _root_ident(c.args[0]) or ""
                        if (_MAPPED_HINT_NAME_RE.search(arg0_str) or r0 in mapped_ptr_var_names) and not _MAPPED_GPU_SCOPE_OK_RE.search(_ctx_window(orig_lines, c.line)):
                            _emit(
                                "SYNC-18_MAPPED_HOST_GPU_SCOPE_ATOMIC",
                                "HIGH",
                                c.line,
                                f"Device-scope `{tc}({arg0_str[:40]})` on host-mapped memory without `__threadfence_system()` or `{tc}_system` -> host CPU / peer contexts may read stale data over PCIe (or `// MAPPED_GPU_SCOPE_OK(reason=...)`)",
                            )
            # Suppress unused fn_orig lint while keeping ready for diagnostics
            _ = fn_orig


def _scan_cross_ctx_hazards(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Scan CUDA/C/C++ files for cross-context, cross-stream, and CUDA-Graph shared mutable state hazards."""
    if not files:
        return
    texts = [f.read_bytes().decode("utf-8", errors="replace") for f in files]
    prefetch_cuda_asts(texts)
    for f, txt in zip(files, texts, strict=True):
        _scan_one_file(f, txt, violations, counts)

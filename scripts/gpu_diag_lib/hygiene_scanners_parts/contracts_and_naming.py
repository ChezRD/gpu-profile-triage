"""Dead helper reachability, TU zoo/contracts, naming recommendations, pragmas, and anti-stub scanners."""
from __future__ import annotations

import bisect
import re
from collections import deque
from pathlib import Path
from typing import Any

from ..config_loader import load_domains_and_naming_cfg
from ..cuda_ast import mask_cpp, parse_cuda_source, prefetch_cuda_asts
from .sync_hazards import (
    _ANON_NS_RE,
    _CAP_NAME_SUFFIX_RE,
    _CEIL_DIV_RE,
    _COMPILER_NAME_OK_RE,
    _CUB_SWEEP_SUBS,
    _DEAD_HELPER_OK_RE,
    _DISTINCT_ROLE_RE,
    _DYNAMIC_LAUNCH_TOK_RE,
    _HARDCODED_SPLIT_DEF_RE,
    _IDENT_RE,
    _INCLUDE_RE,
    _LAUNCH_MAGIC_OK_RE,
    _MMA_OP_USAGE_RE,
    _MMA_TP_CHECKED_RE,
    _MMA_TP_PRAGMA_RE,
    _PP_ELIF_ELSE_RE,
    _PP_ENDIF_RE,
    _PP_IF_RE,
    _PURE_NUMERIC_EXPR_RE,
    _RUNG_DIR_RE,
)


def _scan_dead_helpers(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> dict[str, Any]:
    """C++/CUDA deadwood analogue: find unused `__device__`/`__forceinline__`/`inline`/`static` helpers via fixed-point reachability."""
    masked_files: list[str] = []
    helpers: list[dict[str, Any]] = []
    # Per-file sorted list of (span_start, span_end, kind, helper_name) for own-header/body/fwd-decl classification
    file_spans: list[list[tuple[int, int, str, str]]] = []

    texts = [f.read_bytes().decode("utf-8", errors="replace") for f in files]
    prefetch_cuda_asts(texts)
    for fi, (f, txt) in enumerate(zip(files, texts, strict=True)):
        orig_lines = txt.splitlines()
        parsed = parse_cuda_source(txt)
        masked_files.append(parsed.masked_no_str)
        spans: list[tuple[int, int, str, str]] = []
        file_spans.append(spans)
        for h in parsed.helpers:
            sname = h["name"]
            if h["kind"] == "fwd_decl":
                spans.append((int(h["name_start"]), int(h["name_end"]), "fwd_decl", sname))
                continue
            line_no = int(h["line"])
            ctx = "\n".join(orig_lines[max(0, line_no - 4) : min(len(orig_lines), line_no + 1)])
            if not _DEAD_HELPER_OK_RE.search(ctx):
                helpers.append({
                    "file_idx": fi,
                    "file": str(f),
                    "name": sname,
                    "line": line_no,
                    "def_start": int(h["def_start"]),
                    "body_start": int(h["body_start"]),
                    "body_end": int(h["body_end"]),
                })
                spans.append((int(h["def_start"]), int(h["body_start"]), "header", sname))
                spans.append((int(h["body_start"]), int(h["body_end"]), "body", sname))

    helper_names = {h["name"] for h in helpers}
    if not helper_names:
        return {"total_helpers_scanned": 0, "dead_count": 0, "dead_helpers": []}

    # Build call/reference graph across all scanned files (using full `masked` incl. macro bodies!)
    live_roots: set[str] = set()
    edges: dict[str, set[str]] = {}

    for fi, masked in enumerate(masked_files):
        spans = sorted(file_spans[fi], key=lambda x: x[0])
        starts = [s[0] for s in spans]
        for m in _IDENT_RE.finditer(masked):
            tok = m.group(0)
            if tok not in helper_names:
                continue
            pos = m.start()
            # Locate enclosing span via binary search
            idx = bisect.bisect_right(starts, pos) - 1
            owner_kind: str | None = None
            owner_name: str | None = None
            if idx >= 0:
                sp_s, sp_e, sp_k, sp_n = spans[idx]
                if sp_s <= pos < sp_e:
                    owner_kind = sp_k
                    owner_name = sp_n
            if owner_kind == "fwd_decl" and owner_name == tok:
                continue
            if owner_kind in ("header", "body") and owner_name is not None:
                if owner_name == tok:
                    # Own name in signature or self-recursion does NOT keep it alive
                    continue
                edges.setdefault(owner_name, set()).add(tok)
            else:
                live_roots.add(tok)

    # Fixed-point BFS reachability from live roots (true deadwood transitive pruning)
    live: set[str] = set(live_roots)
    q: deque[str] = deque(live_roots)
    while q:
        u = q.popleft()
        for v in edges.get(u, ()):
            if v not in live:
                live.add(v)
                q.append(v)

    dead_list: list[dict[str, Any]] = []
    for h in helpers:
        if h["name"] not in live:
            dead_list.append({
                "name": h["name"],
                "file": h["file"],
                "line": h["line"],
            })
            counts["dead_helper_count"] += 1
            violations.append({
                "rule": "DEAD_DEVICE_HELPER",
                "severity": "HIGH",
                "file": h["file"],
                "line": h["line"],
                "snippet": (
                    f"Unused __device__/inline/static helper `{h['name']}` (0 live callers across scanned TUs) -> "
                    "delete dead helper or wire it into an active kernel/callsite"
                ),
            })

    return {
        "total_helpers_scanned": len(helpers),
        "dead_count": len(dead_list),
        "dead_helpers": dead_list,
    }


def _kernel_op_subfamily(name: str) -> str | None:
    """Group overlapping __global__ kernel names into canonical op sub-families for zoo detection."""
    s = name.lower()
    if re.search(r"split_?kv.*reduce|reduce.*split_?kv", s):
        return "attn_splitkv_reduce"
    if re.search(r"attn.*decode|decode.*attn", s) and not re.search(r"split_?kv|reduce|merge", s):
        return "attn_decode"
    if re.search(r"attn.*verify|verify.*attn", s) and not re.search(r"split_?kv|reduce|merge", s):
        return "attn_verify"
    if re.search(r"attn.*split_?kv|split_?kv.*attn", s) and not re.search(r"reduce|merge", s):
        return "attn_splitkv_stage1"
    if re.search(r"attn.*merge|merge.*attn", s):
        return "attn_splitkv_merge"
    if re.search(r"kv.*score|score.*kv_pages", s):
        return "kv_score"
    if re.search(r"kv.*select|select.*kv_pages", s):
        return "kv_select"
    if re.search(r"flash_attn.*imma|imma.*flash_attn", s):
        return "attn_flash_imma"
    if re.search(r"lm_head.*argmax|unembed.*argmax", s):
        return "lm_head_argmax"
    return None


def _scan_tu_zoo_and_contracts(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Check (1) duplicate #includes per TU, (2) parallel duplicate kernel families, (3) hardcoded split/launch magic."""
    kernel_families: dict[tuple[str, str], list[dict[str, Any]]] = {}

    texts = [f.read_bytes().decode("utf-8", errors="replace") for f in files]
    prefetch_cuda_asts(texts)
    for f, txt in zip(files, texts, strict=True):
        parsed = parse_cuda_source(txt)
        clean_txt = parsed.masked_comments_only
        lines = clean_txt.splitlines()
        orig_lines = txt.splitlines()
        p_norm = str(f).replace("\\", "/")
        rung_m = _RUNG_DIR_RE.search(p_norm)
        rung_tag = rung_m.group(1) if rung_m else ""

        # 1) Duplicate #includes within the same TU & preprocessor branch path
        branch_stack: list[int] = []
        branch_id_counter = 0
        seen_includes: dict[tuple[str, tuple[int, ...]], int] = {}
        for idx, ln in enumerate(lines, 1):
            stripped = ln.strip()
            if stripped.startswith("//"):
                continue
            if _PP_IF_RE.match(ln):
                branch_id_counter += 1
                branch_stack.append(branch_id_counter)
                continue
            if _PP_ELIF_ELSE_RE.match(ln):
                if branch_stack:
                    branch_id_counter += 1
                    branch_stack[-1] = branch_id_counter
                continue
            if _PP_ENDIF_RE.match(ln):
                if branch_stack:
                    branch_stack.pop()
                continue
            m_inc = _INCLUDE_RE.match(ln)
            if m_inc:
                inc_path = m_inc.group(2).strip()
                if inc_path.endswith((".def", ".inc", ".x", ".inl")):
                    continue
                hdr = inc_path
                # Check if already included at current branch path OR any ancestor prefix (always-active outer scope)
                dup_line: int | None = None
                for k_len in range(len(branch_stack), -1, -1):
                    prev = seen_includes.get((hdr, tuple(branch_stack[:k_len])))
                    if prev is not None:
                        dup_line = prev
                        break
                if dup_line is not None:
                    counts["duplicate_includes"] += 1
                    violations.append({
                        "rule": "DUPLICATE_INCLUDE",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": idx,
                        "snippet": f"Duplicate #include `{m_inc.group(2)}` (first included at line {dup_line})",
                    })
                else:
                    seen_includes[(hdr, tuple(branch_stack))] = idx

        # 2) Hardcoded split/tile constants & hardcoded non-pow2/division magic grid literals in `<<<grid, block>>>`
        for idx, ln in enumerate(lines, 1):
            orig_ln = orig_lines[idx - 1] if idx - 1 < len(orig_lines) else ""
            if _LAUNCH_MAGIC_OK_RE.search(orig_ln):
                continue
            m_sp = _HARDCODED_SPLIT_DEF_RE.search(ln)
            if m_sp:
                sp_name = m_sp.group(1) or m_sp.group(3) or ""
                sp_val = int(m_sp.group(2) or m_sp.group(4) or "0")
                ctx_win = "\n".join(orig_lines[max(0, idx - 3) : min(len(orig_lines), idx + 2)]).lower()
                is_cap_name = bool(_CAP_NAME_SUFFIX_RE.search(sp_name))
                is_non_pow2_or_split = ("split" in sp_name.lower()) or (sp_val >= 64 and (sp_val & (sp_val - 1)) != 0)
                if (
                    sp_val >= 2
                    and not is_cap_name
                    and is_non_pow2_or_split
                    and not re.search(r"makespan|gpu_?profile|policy|sm_?count|workspace", ctx_win)
                ):
                    counts["hardcoded_launch_magic"] += 1
                    violations.append({
                        "rule": "HARDCODED_LAUNCH_MAGIC",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": idx,
                        "snippet": f"Hardcoded split/tile constant `{sp_name}={sp_val}` without runtime GPU profile/makespan policy -> compute dynamically from runtime sequence length & sm_count",
                    })
        for launch in parsed.launches:
            lno = int(launch["line"])
            orig_ln = orig_lines[lno - 1] if 0 <= lno - 1 < len(orig_lines) else ""
            if _LAUNCH_MAGIC_OK_RE.search(orig_ln):
                continue
            grid_expr = str(launch["grid"])
            for dim_e in launch.get("grid_dims") or []:
                de = str(dim_e).strip()
                if not de or _DYNAMIC_LAUNCH_TOK_RE.search(de) or _CEIL_DIV_RE.fullmatch(de):
                    continue
                if _PURE_NUMERIC_EXPR_RE.fullmatch(de):
                    nums = [int(x.rstrip("uUlL"), 0) for x in re.findall(r"\b(?:0[xX][0-9a-fA-F]+|\d+)[uUlL]*\b", de)]
                    has_magic_div = ("/" in de and any(n >= 64 for n in nums))
                    has_non_pow2_magic = any(n >= 24 and (n & (n - 1)) != 0 for n in nums)
                    if has_magic_div or has_non_pow2_magic:
                        counts["hardcoded_launch_magic"] += 1
                        violations.append({
                            "rule": "HARDCODED_LAUNCH_MAGIC",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": lno,
                            "snippet": f"Hardcoded magic grid `{grid_expr}` in `<<<...>>>` with no link to runtime GPU profile/shape",
                        })
                        break

        # 3) Collect `__global__` kernels for parallel/duplicate kernel family zoo check
        for g in parsed.globals:
            kname = g["name"]
            subfam = _kernel_op_subfamily(kname)
            if not subfam:
                continue
            line_no = int(g["line"])
            header_ctx = "\n".join(orig_lines[max(0, line_no - 4) : min(len(orig_lines), line_no + 1)])
            if _DISTINCT_ROLE_RE.search(header_ctx):
                continue
            kernel_families.setdefault((subfam, rung_tag), []).append({
                "name": kname,
                "file": str(f),
                "line": line_no,
            })

    for (subfam, _rung), ents in sorted(kernel_families.items()):
        uniq_names = list(dict.fromkeys(e["name"] for e in ents))
        if len(uniq_names) >= 2:
            primary = ents[0]
            for dup in ents[1:]:
                if dup["name"] == primary["name"]:
                    continue
                counts["duplicate_kernel_families"] += 1
                violations.append({
                    "rule": "DUPLICATE_KERNEL_FAMILY",
                    "severity": "HIGH",
                    "file": dup["file"],
                    "line": dup["line"],
                    "snippet": (
                        f"Parallel kernel zoo in family `{subfam}`: `{dup['name']}` duplicates `{primary['name']}` "
                        f"({Path(primary['file']).name}:{primary['line']}) -> unify into one shared template "
                        "(or annotate `// DISTINCT_KERNEL_ROLE(reason=...)` if strictly non-overlapping)"
                    ),
                })


_NAMING_OK_RE = re.compile(r"NAMING_SCHEME_OK\s*\(\s*reason\s*=\s*[^)]{5,}\)")
_SNAKE_CASE_STEM_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_RUNG_FILE_STEM_RE = re.compile(r"^(?:r\d+[a-z]?_[a-z0-9_]+|arch_[a-z0-9_]+)$")
_GENERIC_FILE_STEM_RE = re.compile(r"^(?:kernels?|misc|utils?\d*|helpers?\d*|common_kernels?|tmp[a-z0-9_]*|foo[a-z0-9_]*|bar[a-z0-9_]*)$")
_HARNESS_FILE_STEM_RE = re.compile(r"^(?:test|bench|probe|check|main)(?:_|$)")
_HARNESS_DIR_NAMES = frozenset({"test", "tests", "bench", "benches", "benchmarks", "examples"})
_HARNESS_KERNEL_PREFIX_RE = re.compile(r"^k_(?:test|bench|stress|probe|check|dummy|mock|verify|parity)_")
_RUNG_STEM_PREFIX_RE = re.compile(r"^(r\d+[a-z]?)_")
_WORKFLOW_JARGON_IDENT_RE = re.compile(
    r"(?:^|_)(?:"
    r"plan\d+|p[5-9]|p1[0-9]|phase(?:[4-9]|\d{2,})|stage(?:[5-9]|\d{2,})|task\d+[a-z]?|sprint\d+|ticket\d+|"
    r"t\d+_\d+|bug_?p\d+(?:_\d+)?|mat_\d+|step\d{2,}|"
    r"wip|kb_?opt(?:imized)?"
    r")(?:_|$)",
    re.IGNORECASE,
)
_WORKFLOW_JARGON_COMMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"plan\s*[-#]?\s*\d+|"
    r"task\s*[-#]?\s*\d+[a-z]?|"
    r"sprint\s*[-#]?\s*\d+|"
    r"ticket\s*[-#]?\s*\d+|"
    r"stage\s*[-#]?\s*(?:[5-9]|\d{2,})(?!\s*(?:[bB]\b|bytes?\b|bits?\b|elems?\b|int|uint|float|half|warps?\b|ctas?\b|rows?\b|cols?\b|tiles?\b|vecs?\b|words?\b|lanes?\b|kib\b|mib\b|kb\b|mb\b))|"
    r"phase\s*[-#]?\s*(?:[4-9]|\d{2,})\b|"
    r"bug[-_\s]?p\d+(?:[-_]\d+)?\b|"
    r"mat[-_]\d+\b|"
    r"step[-_\s]?\d{2,}\b|"
    r"\xa7\s*\d+(?:\.\d+|[a-z])?|"
    r"kb[-_\s]+opt(?:imized|imization)?\b"
    r")|(?:^|[_\W])(t\d+_\d+)(?=$|[_\W])",
    re.IGNORECASE,
)
_WORKFLOW_JARGON_CASE_COMMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])\x54\d+\.\d+(?:\.\d+)?(?![A-Za-z0-9_])"
)
_CANONICAL_OP_TOKEN_RE = re.compile(
    r"(?:^|_)(?:"
    + "|".join(load_domains_and_naming_cfg()["naming"]["canonical_op_tokens"])
    + r")(?:_|$)"
)


def _is_harness_path(f: Path) -> bool:
    if _HARNESS_FILE_STEM_RE.match(f.stem.lower()):
        return True
    return any(part.lower() in _HARNESS_DIR_NAMES for part in f.parts[:-1])


def _extract_comment_spans(txt: str) -> list[tuple[int, str]]:
    """Return `(line_no, comment_text)` tuples for all `//` and `/* ... */` comments."""
    spans: list[tuple[int, str]] = []
    i = 0
    n = len(txt)
    line_no = 1
    while i < n:
        ch = txt[i]
        if ch == "\n":
            line_no += 1
            i += 1
        elif ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if txt[i] == "\\" and i + 1 < n:
                    if txt[i + 1] == "\n":
                        line_no += 1
                    i += 2
                    continue
                if txt[i] == "\n":
                    line_no += 1
                if txt[i] == q:
                    i += 1
                    break
                i += 1
        elif ch == "/" and i + 1 < n and txt[i + 1] == "/":
            start_ln = line_no
            j = txt.find("\n", i + 2)
            if j == -1:
                j = n
            spans.append((start_ln, txt[i + 2 : j]))
            i = j
        elif ch == "/" and i + 1 < n and txt[i + 1] == "*":
            start_ln = line_no
            j = txt.find("*/", i + 2)
            if j == -1:
                j = n
            seg = txt[i + 2 : j]
            spans.append((start_ln, seg))
            line_no += seg.count("\n")
            i = j + 2 if j < n else n
        else:
            i += 1
    return spans


def _scan_naming_recommendations(files: list[Path]) -> list[dict[str, Any]]:
    """Advisory-only rung, op-domain & workflow-jargon naming scanner (NEVER blocks hygiene/strict).

    Recommended portable scheme (keeps `gpu_diag.py` op/KB matchers deterministic):
      - Dirs: `arch/` (`arch_common.cuh`, `arch_ops.cuh`, `r<N>[a-z]?_<arch>_ops.cuh`),
              `rungs/` (`r<N>[a-z]?_<arch>.cu`), and op dirs (`attn/`, `gemm/`, `ssm/`, `epilogue/`, `gather/`, `core/`).
      - Kernels: `k_[<rung>_]<op_domain>_<mechanism_or_stage>[_<variant>]` (lowercase snake_case).
      - Zero plan/phase/stage/task/agent workflow jargon (`plan8`, `p8_`, `Task 0a`, `KB-optimized`) in paths, symbols, or comments.
    Agents MUST ask the user before renaming existing files or kernels.
    """
    recs: list[dict[str, Any]] = []
    seen_jargon_dirs: set[Path] = set()
    for f in files:
        if f.suffix not in (".cu", ".cuh"):
            continue
        txt = f.read_bytes().decode("utf-8", errors="replace")
        orig_lines = txt.splitlines()
        stem = f.stem
        parent_name = f.parent.name.lower()
        is_harness = _is_harness_path(f)
        first_code_idx = next(
            (i for i, ln in enumerate(orig_lines) if ln.strip() and not ln.strip().startswith(("//", "/*", "*", "#pragma", "#include"))),
            len(orig_lines),
        )
        file_opt_out = bool(_NAMING_OK_RE.search("\n".join(orig_lines[:first_code_idx])))

        # NAMING-04 (dir / filename): catch plan/phase/stage/task/wip jargon even in test/bench files
        if not file_opt_out:
            if f.parent not in seen_jargon_dirs:
                dm = _WORKFLOW_JARGON_IDENT_RE.search(parent_name)
                if dm:
                    seen_jargon_dirs.add(f.parent)
                    tok = dm.group(0).strip("_")
                    recs.append({
                        "rule": "NAMING-04_WORKFLOW_JARGON",
                        "severity": "ADVISORY",
                        "file": str(f.parent),
                        "line": 1,
                        "symbol": f.parent.name,
                        "snippet": (
                            f"Directory `{f.parent.name}/` contains plan/workflow token `{tok}` — "
                            "name directories by domain/architecture (ask user before renaming)."
                        ),
                    })
            fm = _WORKFLOW_JARGON_IDENT_RE.search(stem.lower())
            if fm:
                tok = fm.group(0).strip("_")
                recs.append({
                    "rule": "NAMING-04_WORKFLOW_JARGON",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": 1,
                    "symbol": f.name,
                    "snippet": (
                        f"File `{f.name}` contains plan/workflow token `{tok}` — "
                        "name files by algorithm/domain, not plan/phase/task (ask user before renaming)."
                    ),
                })

            # NAMING-04 (comments): summarize workflow/plan/task/KB-optimized jargon once per file
            c_hits: list[tuple[int, str]] = []
            for cln, ctxt in _extract_comment_spans(txt):
                for cm in _WORKFLOW_JARGON_COMMENT_RE.finditer(ctxt):
                    tok = (cm.group(1) or cm.group(0)).strip()
                    if tok:
                        c_hits.append((cln, tok))
                for cm in _WORKFLOW_JARGON_CASE_COMMENT_RE.finditer(ctxt):
                    c_hits.append((cln, cm.group(0).strip()))
            if c_hits:
                uniq_toks = list(dict.fromkeys(tok for _, tok in c_hits))[:4]
                uniq_lns = list(dict.fromkeys(ln for ln, _ in c_hits))[:4]
                tok_s = ", ".join(f"`{t}`" for t in uniq_toks)
                ln_s = ", ".join(f"L{ln}" for ln in uniq_lns)
                more = f" (+{len(c_hits) - len(uniq_lns)} more)" if len(c_hits) > len(uniq_lns) else ""
                recs.append({
                    "rule": "NAMING-04_WORKFLOW_JARGON_COMMENT",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": c_hits[0][0],
                    "symbol": uniq_toks[0],
                    "snippet": (
                        f"Comments contain plan/task jargon ({tok_s} at {ln_s}{more}) — "
                        "document algorithm/contract instead of plan/task IDs."
                    ),
                })

        # NAMING-01: File stem / rung-directory conventions (skip test/bench harness files or header opt-out)
        if not is_harness and not file_opt_out:
            if not _SNAKE_CASE_STEM_RE.match(stem):
                recs.append({
                    "rule": "NAMING-01_FILE_SCHEME",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": 1,
                    "symbol": f.name,
                    "snippet": (
                        f"File `{f.name}` is not lowercase snake_case; use `rungs/r<N>_<arch>.cu` or `<op_domain>/<name>.cuh` "
                        "(ask user before renaming)."
                    ),
                })
            elif _GENERIC_FILE_STEM_RE.match(stem):
                recs.append({
                    "rule": "NAMING-01_FILE_SCHEME",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": 1,
                    "symbol": f.name,
                    "snippet": (
                        f"Generic filename `{f.name}`; use domain/rung name (`attn/kv_*.cuh`, `gemm/gemm_*.cuh`, `rungs/r<N>_<arch>.cu`) "
                        "(ask user before renaming)."
                    ),
                })
            elif parent_name in ("rungs", "arch") and not _RUNG_FILE_STEM_RE.match(stem):
                recs.append({
                    "rule": "NAMING-01_RUNG_FILE_SCHEME",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": 1,
                    "symbol": f.name,
                    "snippet": (
                        f"File `{parent_name}/{f.name}` deviates from rung naming (`r<N>[a-z]?_<arch>.cu` / `arch_<role>.cuh`) "
                        "(ask user before renaming)."
                    ),
                })

        # NAMING-02, NAMING-03 & NAMING-04: __global__ kernel naming, op-matcher token & workflow jargon
        parsed = parse_cuda_source(txt)
        rung_from_file = None
        if parent_name == "rungs":
            mr = _RUNG_STEM_PREFIX_RE.match(stem)
            if mr:
                rung_from_file = mr.group(1)

        seen_k: set[tuple[str, int]] = set()
        for g in parsed.globals:
            kname = g["name"]
            line_no = int(g["line"])
            if (kname, line_no) in seen_k:
                continue
            seen_k.add((kname, line_no))
            if file_opt_out:
                continue
            ctx = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no)])
            if _NAMING_OK_RE.search(ctx):
                continue
            k_low = kname.lower()
            has_k_prefix = kname.startswith("k_") and _SNAKE_CASE_STEM_RE.match(kname)
            if not has_k_prefix:
                suggested_prefix = f"k_{rung_from_file}_" if rung_from_file else "k_"
                recs.append({
                    "rule": "NAMING-02_KERNEL_PREFIX",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": line_no,
                    "symbol": kname,
                    "snippet": (
                        f"Kernel `{kname}` deviates from lowercase `{suggested_prefix}<op_domain>_<stage>[_<variant>]` "
                        "(ask user before renaming)."
                    ),
                })
            elif rung_from_file and not kname.startswith(f"k_{rung_from_file}_"):
                recs.append({
                    "rule": "NAMING-02_RUNG_KERNEL_PREFIX",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": line_no,
                    "symbol": kname,
                    "snippet": (
                        f"Rung file `rungs/{f.name}` defines `{kname}` without rung prefix `k_{rung_from_file}_` "
                        "(ask user before renaming)."
                    ),
                })
            km_jargon = _WORKFLOW_JARGON_IDENT_RE.search(k_low)
            if km_jargon:
                tok = km_jargon.group(0).strip("_")
                recs.append({
                    "rule": "NAMING-04_WORKFLOW_JARGON",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": line_no,
                    "symbol": kname,
                    "snippet": (
                        f"Kernel `{kname}` embeds plan/workflow token `{tok}` — "
                        "name kernels by op/algorithm, not plan/phase/task (ask user before renaming)."
                    ),
                })
            if not is_harness and not _HARNESS_KERNEL_PREFIX_RE.match(k_low) and not _CANONICAL_OP_TOKEN_RE.search(k_low):
                recs.append({
                    "rule": "NAMING-03_OP_MATCHER_TOKEN",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": line_no,
                    "symbol": kname,
                    "snippet": (
                        f"Kernel `{kname}` has no recognized op token -> `gpu_diag` KB matchers cannot auto-bind it "
                        "(ask user before renaming)."
                    ),
                })
    return recs


def _scan_compiler_pragma_opportunities(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Detect undocumented compiler name-hack smells (`cutlass`/`cub+SweepKernel`) and MMA kernels missing `#pragma nv_mma_throughput`."""
    for f in files:
        if f.suffix not in (".cu", ".cuh"):
            continue
        txt = f.read_bytes().decode("utf-8", errors="replace")
        parsed = parse_cuda_source(txt)
        if not parsed.globals:
            continue
        raw_lines = txt.splitlines()
        has_mma_in_tu = bool(_MMA_OP_USAGE_RE.search(mask_cpp(txt, mask_strings=False)))
        has_anon_ns_cutlass_file = ("cutlass" in f.name) and bool(_ANON_NS_RE.search(parsed.masked_no_str))
        if has_anon_ns_cutlass_file and not _COMPILER_NAME_OK_RE.search(txt[:800]):
            counts["compiler_name_hacks"] = counts.get("compiler_name_hacks", 0) + 1
            violations.append({
                "rule": "COMPILER_NAME_HEURISTIC_HACK",
                "severity": "MEDIUM",
                "file": str(f),
                "line": 1,
                "snippet": (
                    f"Filename `{f.name}` contains `cutlass` with an anonymous `namespace {{` — NVCC mangles it into `_GLOBAL__N__...cutlass_...`, "
                    "silently activating undocumented `cicc`/`ptxas` scheduling heuristics; use explicit `#pragma nv_mma_throughput` (CUDA 13+) instead."
                ),
            })

        seen_g: set[tuple[str, int]] = set()
        for g in parsed.globals:
            kname = str(g["name"])
            line_no = int(g["line"])
            if (kname, line_no) in seen_g:
                continue
            seen_g.add((kname, line_no))
            ctx_lo = max(0, line_no - 9)
            for back_i in range(line_no - 2, ctx_lo - 1, -1):
                if "}" in raw_lines[back_i]:
                    ctx_lo = back_i + 1
                    break
            ctx_str = "\n".join(raw_lines[ctx_lo : min(len(raw_lines), line_no)])
            is_cutlass_sym = "cutlass" in kname
            is_cub_sweep_sym = ("cub" in kname) and any(sub in kname for sub in _CUB_SWEEP_SUBS)
            if (is_cutlass_sym or is_cub_sweep_sym) and not _COMPILER_NAME_OK_RE.search(ctx_str):
                counts["compiler_name_hacks"] = counts.get("compiler_name_hacks", 0) + 1
                kind_s = "`cutlass`" if is_cutlass_sym else "`cub`+`SweepKernel`"
                violations.append({
                    "rule": "COMPILER_NAME_HEURISTIC_HACK",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": line_no,
                    "snippet": (
                        f"Kernel `{kname}` triggers undocumented `ptxas`/`cicc` {kind_s} symbol-name heuristic; "
                        "use explicit `#pragma nv_mma_throughput` (guarded `__CUDACC_VER_MAJOR__ >= 13`) + `ablate` instead."
                    ),
                })

            if not has_mma_in_tu or kname.endswith("_reduce"):
                continue
            if _MMA_TP_PRAGMA_RE.search(ctx_str) or _MMA_TP_CHECKED_RE.search(ctx_str):
                continue
            counts["mma_throughput_opportunities"] = counts.get("mma_throughput_opportunities", 0) + 1
            violations.append({
                "rule": "MMA_THROUGHPUT_PRAGMA_OPPORTUNITY",
                "severity": "INFO",
                "file": str(f),
                "line": line_no,
                "snippet": (
                    f"MMA kernel `{kname}` lacks `#pragma nv_mma_throughput` (CUDA 13.x+, PTX `.pragma \"mma_throughput\"`): "
                    "A/B-test guarded pragma (+3.2%..+11.5% on SwapAB IMMA/IMMA.S4 when 0 B spill & same occ; revert if spills/regresses)."
                ),
            })


_SINGLE_CTA_IF_RE = re.compile(r"\bif\s*\([^;\n]*\bgridDim\.[xyz]\s*==\s*1u?\b")
_RELEASE_FENCE_RE = re.compile(r"\bconsumed_seq\b|st_rel_sys|__threadfence_system\s*\(")
_SILENT_DIM_TRUNC_RE = re.compile(
    r"\bmin\s*\(\s*(?:8|16|24|32|64|128)\s*,\s*(?:max\s*\(\s*[01]\s*,\s*)?"
    r"(?:dim_k|dim_v|rank|k_size|head_dim|d_state|top_k|hist_len|n_slots|k_req)\b"
    r"|\(?\s*\b(dim_k|dim_v|rank|k_size|head_dim|d_state|top_k|hist_len|n_slots|k_req)\s*<\s*"
    r"(?:8|16|24|32|64|128|kMax[A-Za-z0-9_]+)\s*\)?\s*\?\s*\1\s*:\s*(?:8|16|24|32|64|128|kMax[A-Za-z0-9_]+)\b"
)
_ZERO_STUB_PTR_RE = re.compile(
    r"->\s*[a-z][a-z0-9_]*_ptr\s*=\s*(?:0ULL|0u|0|nullptr)\s*;"
)


def _scan_stub_and_deadlock_defects(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Fail-closed static anti-stub guards (BAN-19 single-CTA release deadlock, BAN-20 silent dim cap, BAN-21 zero-ptr stub)."""
    for f in files:
        if f.suffix not in (".cu", ".cuh"):
            continue
        raw = f.read_bytes().decode("utf-8", errors="replace")
        masked_lines = mask_cpp(raw, mask_strings=True).splitlines()
        orig_lines = raw.splitlines()
        for idx, mln in enumerate(masked_lines):
            lno = idx + 1
            if _SINGLE_CTA_IF_RE.search(mln):
                ctx = "\n".join(masked_lines[idx : min(len(masked_lines), idx + 16)])
                if _RELEASE_FENCE_RE.search(ctx):
                    counts["static_bans"] += 1
                    violations.append({
                        "rule": "BAN-19_SINGLE_CTA_RELEASE_DEADLOCK",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": lno,
                        "snippet": (
                            f"`{orig_lines[idx].strip()[:90]}` gates system release / `consumed_seq` on `gridDim.x == 1` "
                            "— deadlocks DMA/ring whenever `gridDim.x > 1`; use multi-CTA completion tracking or fail closed."
                        ),
                    })
            if _SILENT_DIM_TRUNC_RE.search(mln):
                counts["static_bans"] += 1
                violations.append({
                    "rule": "BAN-20_SILENT_DIM_TRUNCATION",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": lno,
                    "snippet": (
                        f"Silent runtime dimension clamp `{orig_lines[idx].strip()[:90]}` drops elements beyond hardcoded ceiling "
                        "— tile/loop over full dimension or fail closed via `static_assert`/fault code."
                    ),
                })
            if _ZERO_STUB_PTR_RE.search(mln):
                counts["static_bans"] += 1
                violations.append({
                    "rule": "BAN-21_ZERO_STUB_PTR_FIELD",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": lno,
                    "snippet": (
                        f"Unconditional zero pointer stub `{orig_lines[idx].strip()[:90]}` in GPU descriptor "
                        "— wire real pointer or remove dangling field."
                    ),
                })




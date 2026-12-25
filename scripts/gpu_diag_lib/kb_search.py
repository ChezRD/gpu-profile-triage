"""Stdlib BM25 full-text KB recipe search and fail-closed KB integrity linter."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .kb_routing import BOTTLENECK_ALIASES

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
    "using", "via", "when", "with", "without", "how", "why", "vs",
})

# Pure hardware/CUDA/SASS domain synonym expansion (zero engine/framework names)
_DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "umma": ("tcgen05", "sm_100"),
    "tcgen05": ("umma", "sm_100"),
    "imma": ("dp4a", "int8"),
    "dp4a": ("imma", "int8"),
    "smem": ("shared", "bank"),
    "bc": ("bank", "conflict", "swizzle"),
    "swizzle": ("xor", "bank", "conflict"),
    "ldgsts": ("cp.async", "async"),
    "cp.async": ("ldgsts", "async"),
    "tma": ("utmaldg", "utmastg", "sm_90"),
    "ex2": ("exp2", "mufu", "softmax"),
    "exp2": ("ex2", "mufu", "softmax"),
    "sfu": ("mufu", "vq_mufu"),
    "mufu": ("sfu", "ex2"),
    "sm89": ("sm_89", "ada"),
    "ada": ("sm_89",),
    "sm90": ("sm_90", "hopper"),
    "hopper": ("sm_90", "wgmma"),
    "sm100": ("sm_100", "blackwell", "tcgen05"),
    "sm120": ("sm_120", "blackwell"),
    "gdn": ("deltanet", "wy", "recurrence"),
    "deltanet": ("gdn", "wy", "recurrence"),
    "ozaki": ("ozaki-2", "ozaki-3", "mantissa"),
    "ldsm": ("ldmatrix", "swizzle"),
    "ldmatrix": ("ldsm", "swizzle"),
    "sts128": ("sts.128", "bank", "swizzle"),
    "spill": ("stl", "ldl", "register"),
    "pdl": ("griddepcontrol", "prologue"),
    "clc": ("clusterlaunchcontrol", "work-stealing"),
    "l2": ("persisting", "flush", "cache"),
    "e0m3": ("omma", "sm_120", "int4", "scale_vec"),
    "e3m4": ("qmma", "sm_120", "int5", "int6"),
    "omma": ("e0m3", "fp4", "sm_120"),
    "qmma": ("e3m4", "fp8", "sm_89", "sm_120"),
    "redux": ("reduce_max_sync", "warp", "absmax"),
    "f2ip": ("cvt.pack", "int8", "pack"),
    "swar": ("lop3", "sub-byte", "unpack"),
    "mxfp4": ("e8m0", "e2m1", "prmt"),
    "e8m0": ("mxfp4", "octave", "spread"),
    "w4a8": ("ldsm", "imma", "kscalek", "int16"),
    "w2a4": ("ldsm", "imma.s4", "0x83b"),
    "flatk16b": ("flat", "zero-swizzle", "gemv", "imma", "ldsm"),
    "fwht": ("hadamard", "bar.sync", "butterfly"),
    "hadamard": ("fwht", "bar.sync", "rotation"),
    "nvrtc": ("pch", "precompiled", "autotune"),
    "pch": ("nvrtc", "precompiled", "heap"),
    "raster": ("group_m", "l2", "swizzle"),
    "streamk": ("stream-k", "wave", "merge", "divisor"),
    "rcp": ("mufu.rcp", "0x7ef311c2", "newton", "sfu"),
    "rsq": ("rsqrt", "mufu.rsq", "0x5f375a86", "sfu"),
    "rsqrt": ("rsq", "mufu.rsq", "0x5f375a86", "sfu"),
    "lg2": ("log2", "mufu.lg2", "sfu"),
    "log2": ("lg2", "mufu.lg2", "sfu"),
    "tanh": ("mufu.tanh", "silu", "sigmoid", "sfu"),
    "silu": ("tanh", "mufu.tanh", "epilogue"),
    "crt": ("ozaki", "coprime", "moduli", "modulo"),
    "modulo": ("mod", "crt", "ozaki", "12582912"),
    "f2i": ("vq_mufu", "f2ip", "magic-bias"),
    "i2f": ("vq_mufu", "i2fp", "int_pipe"),
    "i2fp": ("f2ip", "int_pipe", "vq_mufu"),
    "vimnmx3": ("fmnmx3", "clamp", "sm_90"),
    "fmnmx3": ("vimnmx3", "ffma2", "sm_100"),
    "ffma2": ("fadd2", "fmul2", "fp32x2", "sm_100"),
    "esc": ("ozaki", "unsigned", "slice", "exponent"),
    "numa": ("ccx", "interleave", "threads", "offload"),
    "ccx": ("numa", "threads", "offload", "barrier"),
    "dimm": ("thermal", "throttle", "ddr4", "ddr5", "offload"),
    "skew": ("router", "decaying", "cache", "weak-skew", "moe"),
    "decaying": ("cache", "lfu", "lru", "skew", "moe"),
    "interleave": ("numa", "channels", "ddr4", "offload"),
    "belady": ("route-sim", "lru", "heat", "cache", "moe"),
    "pruning": ("tree", "draft", "budgeting", "cold", "moe"),
    "budgeting": ("moe-spec", "coprune", "pruning", "cold", "moe"),
    "btrfs": ("zstd", "nodatacow", "chattr", "o_direct", "nvme"),
    "zstd": ("btrfs", "nodatacow", "chattr", "o_direct", "compression"),
    "nodatacow": ("btrfs", "chattr", "zstd", "o_direct", "cow"),
    "tmpfs": ("o_direct", "einval", "mincore", "nvme", "cgroup"),
    "p2p": ("posted-write", "iommu", "acs", "all-reduce", "pcie"),
    "mmproj": ("vision", "vit", "lent-vram", "streaming", "multimodal"),
    "nvfp4": ("e2m1", "ue4m3", "two-limb", "limb", "fp16"),
    "v-skip": ("sparsity", "softmax", "decode", "attention", "anti"),
    "qjl": ("turboquant", "polarquant", "fwht", "kv-cache", "residual"),
    "turboquant": ("qjl", "polarquant", "fwht", "kv-cache", "rotated"),
    "batch-invariant": ("determinism", "split_size", "split-kv", "reproducible", "ulp"),
    "rescaling": ("softmax", "conditional", "flashattention", "exp2", "sfu"),
    "piecewise": ("cudagraph", "graph_pool", "execupdate", "vram", "buckets"),
    "page-first": ("layer-first", "hicache", "offload", "dma", "coalescing"),
    "dbo": ("tbo", "alltoall", "shared-expert", "overlap", "ep"),
    "syncthreads": ("barrier", "bar.sync", "its", "divergence", "uniformity"),
    "syncwarp": ("bar.warp.sync", "its", "activemask", "shfl", "mask"),
    "its": ("syncthreads", "syncwarp", "activemask", "divergence", "reconverge"),
    "activemask": ("syncwarp", "its", "mask", "divergence", "collective"),
    "mbarrier": ("try_wait", "parity", "expect_tx", "inval", "proxy"),
    "uniformity": ("divergence", "syncthreads", "barrier", "clang", "llvm"),
    "synccheck": ("racecheck", "sanitize", "mbarrier", "divergence", "syncwarp"),
    "racecheck": ("synccheck", "sanitize", "hazard", "cp.async", "proxy"),
    "decoupled-lookback": ("forward-progress", "coop", "grid.sync", "deadlock", "stream-k"),
    "gpuverify": ("faial", "weft", "scord", "iguard", "verifier"),
}

_VALID_VERDICTS = frozenset({"WIN", "CONDITIONAL", "ANTI"})
_VALID_SOURCES = frozenset({"core", "kb"})
_VALID_BACKENDS = frozenset({"cuda", "metal", "any", "rocm", "sycl", "vulkan", "cpu"})

_PORTABILITY_FORBIDDEN_RE = re.compile(
    r"(?:/home/|/Users/)[A-Za-z0-9_.-]+/"
    r"|\b" + "ci" + r"nq\b"
    r"|" + "ci" + r"nq[-_]"
    r"|\bcargo\s+xtask\b",
    re.I,
)
_REQUIRED_BUNDLE_FILES = (
    "docker/Dockerfile.faial",
    "docker/Dockerfile.cuda-legacy",
    "docker/Dockerfile.cuda-modern",
    "docker/faial_shims/gpu_triage_cuda_shims.h",
)

_BANNED_LEAK_RE = re.compile(
    r"\b(?:OPT_[A-Z0-9_]+|SGL_[A-Z0-9_]+|VLLM_[A-Z0-9_]+|MLX_[A-Z0-9_]+|TORCH_[A-Z0-9_]+|TRITON_[A-Z0-9_]+"
    r"|sglang|vllm|pytorch|flashinfer|deepgemm|tensorrt-llm|trt-llm|inference-engine|runs/|task/|RESULT\.md)\b",
    re.I,
)
_RECIPE_LINK_RE = re.compile(r"\]\(((?:recipes/)?[a-z0-9][a-z0-9._-]*\.md)\)")
_COUNT_DOC_RE = re.compile(
    r"(?:Total recipes:\s*\*\*(\d+)\*\*|\b(\d+)\s+(?:`?WIN`?/`?CONDITIONAL`?/`?ANTI`?\s+)?recipes\b)",
    re.I,
)


def _tokenize(text: str) -> list[str]:
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        out.append(raw)
        if "-" in raw or "_" in raw or "." in raw:
            for part in re.split(r"[-_.]", raw):
                if len(part) >= 2 and part not in _STOPWORDS and part != raw:
                    out.append(part)
    return out


def _expand_query_terms(query: str) -> list[tuple[str, float]]:
    """Return weighted (term, boost) pairs with domain synonym expansion (originals=1.0, synonyms=0.45)."""
    base = _tokenize(query)
    weights: dict[str, float] = {}
    for tok in base:
        weights[tok] = max(weights.get(tok, 0.0), 1.0)
        for syn in _DOMAIN_SYNONYMS.get(tok, ()):
            for st in _tokenize(syn):
                weights[st] = max(weights.get(st, 0.0), 0.45)
    return list(weights.items())


def _backend_ok(recipe_backend: str, target: str) -> bool:
    t = target.strip().lower()
    if t in ("", "all", "*"):
        return True
    parts = {p.strip().lower() for p in recipe_backend.split(",") if p.strip()}
    return "any" in parts or t in parts


def _best_snippet(body: str, query_terms: set[str], fallback: str) -> str:
    best_line = ""
    best_hits = 0
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("|---") or s.startswith("```"):
            continue
        low = s.lower()
        hits = sum(1 for t in query_terms if t in low)
        if hits > best_hits:
            best_hits = hits
            best_line = s
    chosen = best_line or fallback
    return (chosen[:177] + "...") if len(chosen) > 180 else chosen


def search_recipes_bm25(
    recipes: list[dict[str, str]],
    search_text: str,
    *,
    op: str | None = None,
    bottleneck: str | None = None,
    backend: str = "cuda",
    verdict: str | None = None,
    source: str | None = None,
    top: int = 15,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Pure-stdlib Okapi BM25 full-text search across recipe metadata AND full `.md` bodies."""
    weighted_terms = _expand_query_terms(search_text)
    if not weighted_terms:
        return []
    v_set = {v.strip().upper() for v in verdict.split(",") if v.strip()} if verdict else None
    bn_targets = BOTTLENECK_ALIASES.get(bottleneck.lower(), {bottleneck.lower()}) if bottleneck else None

    docs: list[dict[str, Any]] = []
    df: Counter[str] = Counter()
    total_len = 0

    for r in recipes:
        if not _backend_ok(r["backend"], backend):
            continue
        if op and op.lower() not in r["op"].lower():
            continue
        if bn_targets and not any(bt in r["bottleneck"].lower() for bt in bn_targets):
            continue
        if v_set and r["verdict"].upper() not in v_set:
            continue
        if source and source.lower() != r["source"].lower():
            continue

        body = ""
        p_str = r.get("path", "")
        if p_str:
            p = Path(p_str)
            if p.is_file():
                body = p.read_text(encoding="utf-8", errors="replace")

        # Weighted term frequencies: meta (3x) + hook (2x) + full body (1x)
        tf: Counter[str] = Counter()
        meta_toks = _tokenize(f"{r['id']} {r['op']} {r['bottleneck']}")
        hook_toks = _tokenize(r.get("hook", ""))
        body_toks = _tokenize(body)
        for t in meta_toks:
            tf[t] += 3
        for t in hook_toks:
            tf[t] += 2
        for t in body_toks:
            tf[t] += 1

        doc_len = max(1, len(meta_toks) + len(hook_toks) + len(body_toks))
        total_len += doc_len
        for term in tf:
            df[term] += 1
        docs.append({"recipe": r, "tf": tf, "len": doc_len, "body": body})

    n_docs = len(docs)
    if n_docs == 0:
        return []
    avgdl = max(1.0, total_len / n_docs)
    orig_terms = {t for t, w in weighted_terms if w >= 0.9}

    scored: list[dict[str, Any]] = []
    for d in docs:
        score = 0.0
        matched: list[str] = []
        dl = d["len"]
        tf = d["tf"]
        for term, boost in weighted_terms:
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            score += boost * idf * (freq * (k1 + 1.0) / denom)
            if term not in matched:
                matched.append(term)
        if score <= 0.0:
            continue
        r = d["recipe"]
        # Exact phrase bonus when multi-word query appears verbatim
        phrase = search_text.strip().lower()
        if " " in phrase and (phrase in r.get("hook", "").lower() or phrase in d["body"].lower()):
            score *= 1.25
        item = dict(r)
        item["bm25_score"] = round(score, 3)
        item["matched_terms"] = matched[:10]
        item["snippet"] = _best_snippet(d["body"], orig_terms or set(matched), r.get("hook", ""))
        scored.append(item)

    v_rank = {"WIN": 0, "ANTI": 1, "CONDITIONAL": 2}
    scored.sort(key=lambda x: (-x["bm25_score"], v_rank.get(x["verdict"], 9), x["id"]))
    return scored[:top] if top > 0 else scored


def lint_kb(
    skill_dir: Path,
    *,
    load_recipe_index_fn: Any,
    check_doc_counts: bool = True,
    check_portability: bool = True,
) -> dict[str, Any]:
    """Fail-closed KB integrity gate across recipes-index.md, all recipe cards, cross-links, leaks, and doc counts."""
    ref_dir = skill_dir / "references"
    index_path = ref_dir / "recipes-index.md"
    recipes_dir = ref_dir / "recipes"

    errors: list[str] = []
    warnings: list[str] = []

    if not index_path.is_file():
        return {
            "kind": "kb_lint",
            "passed": False,
            "error_count": 1,
            "warning_count": 0,
            "errors": [f"Missing index file: {index_path}"],
            "warnings": [],
            "stats": {},
        }
    if not recipes_dir.is_dir():
        return {
            "kind": "kb_lint",
            "passed": False,
            "error_count": 1,
            "warning_count": 0,
            "errors": [f"Missing recipes directory: {recipes_dir}"],
            "warnings": [],
            "stats": {},
        }

    indexed = load_recipe_index_fn(index_path)
    md_files = sorted(recipes_dir.glob("*.md"))
    file_ids = {p.stem for p in md_files}
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    indexed_ids: set[str] = set()

    for r in indexed:
        rid = r["id"]
        if rid in seen_ids:
            dup_ids.append(rid)
        seen_ids.add(rid)
        indexed_ids.add(rid)

        if not r.get("path") or not Path(r["path"]).is_file():
            errors.append(f"INDEX_MISSING_FILE: `{rid}` is listed in recipes-index.md but `{recipes_dir / (rid + '.md')}` does not exist.")
        if r["verdict"] not in _VALID_VERDICTS:
            errors.append(f"INVALID_VERDICT: `{rid}` has verdict `{r['verdict']}` (expected {sorted(_VALID_VERDICTS)}).")
        if r["source"] not in _VALID_SOURCES:
            errors.append(f"INVALID_SOURCE: `{rid}` has source `{r['source']}` (expected {sorted(_VALID_SOURCES)}).")
        be_parts = [p.strip().lower() for p in r["backend"].split(",") if p.strip()]
        bad_be = [p for p in be_parts if p not in _VALID_BACKENDS]
        if not be_parts or bad_be:
            errors.append(f"INVALID_BACKEND: `{rid}` has invalid backend `{r['backend']}`.")
        if not r["op"].strip() or not r["bottleneck"].strip() or not r["hook"].strip():
            errors.append(f"EMPTY_METADATA: `{rid}` has empty op/bottleneck/hook column.")
        for col in ("op", "bottleneck", "backend", "verdict", "hook"):
            m = _BANNED_LEAK_RE.search(r[col])
            if m:
                errors.append(f"BANNED_LEAK_INDEX: `{rid}.{col}` matched forbidden token `{m.group(0)}`.")

    if dup_ids:
        errors.append(f"DUPLICATE_IDS: duplicate recipe IDs in recipes-index.md: {sorted(set(dup_ids))}")

    orphans = sorted(file_ids - indexed_ids)
    if orphans:
        errors.append(f"ORPHAN_RECIPE_FILES: {len(orphans)} `.md` file(s) not listed in recipes-index.md: {orphans[:10]}")

    missing_files = sorted(indexed_ids - file_ids)
    if missing_files:
        errors.append(f"UNBACKED_INDEX_ROWS: {len(missing_files)} indexed ID(s) have no `.md` file: {missing_files[:10]}")

    broken_links = 0
    leak_hits = 0
    structure_errors = 0

    for md in md_files:
        txt = md.read_text(encoding="utf-8", errors="replace")
        has_hdr = bool(re.search(r"^#\s+\S+", txt, re.M) or re.search(r"^---\s*\n(?:[^\n]*\n)*?id:\s*\S+", txt))
        if not has_hdr:
            structure_errors += 1
            errors.append(f"MISSING_TITLE: `{md.name}` lacks `# Title` heading or YAML `id:` frontmatter.")
        if not re.search(r"^##\s+.*(?:Mechanism|Rule|Actionable)", txt, re.M | re.I):
            structure_errors += 1
            errors.append(f"MISSING_SECTIONS: `{md.name}` lacks required `## Mechanism` / `## Actionable Rule` heading.")

        # Check all recipe markdown links resolve to existing recipe files
        for lm in _RECIPE_LINK_RE.finditer(txt):
            target = Path(lm.group(1)).name
            if not (recipes_dir / target).is_file():
                broken_links += 1
                errors.append(f"BROKEN_CROSS_LINK: `{md.name}` links to nonexistent `{lm.group(1)}`.")

        # Check full file body prose (excluding the card's own ID header) for forbidden engine/repo/flag leaks
        prose = re.sub(rf"^(?:id:\s*|#\s*`?){re.escape(md.stem)}`?\s*$", "", txt, flags=re.M)
        bm = _BANNED_LEAK_RE.search(prose)
        if bm:
            leak_hits += 1
            errors.append(f"BANNED_LEAK_BODY: `{md.name}` contains forbidden token `{bm.group(0)}`.")

    # Verify documented recipe counts stay in sync across skill docs
    expected_n = len(md_files)
    doc_count_mismatches = 0
    if check_doc_counts:
        for doc_rel in ("SKILL.md", "references/recipes-index.md", "references/gpu-autonomy-and-levers.md"):
            dp = skill_dir / doc_rel
            if not dp.is_file():
                continue
            dtxt = dp.read_text(encoding="utf-8", errors="replace")
            for cm in _COUNT_DOC_RE.finditer(dtxt):
                found_n = int(cm.group(1) or cm.group(2))
                if found_n >= 100 and found_n != expected_n:
                    doc_count_mismatches += 1
                    errors.append(
                        f"DOC_COUNT_MISMATCH: `{doc_rel}` claims `{cm.group(0)}` (expected {expected_n})."
                    )

    portability_violations = 0
    if check_portability:
        for req_rel in _REQUIRED_BUNDLE_FILES:
            if not (skill_dir / req_rel).is_file():
                portability_violations += 1
                errors.append(f"MISSING_BUNDLE_FILE: required self-contained asset `{req_rel}` is missing.")
        scan_files: list[Path] = []
        for top_f in ("SKILL.md",):
            p = skill_dir / top_f
            if p.is_file():
                scan_files.append(p)
        for sub_dir, exts in (
            (ref_dir, {".md"}),
            (skill_dir / "scripts", {".py"}),
            (skill_dir / "docker", {".faial", ".cuda-legacy", ".cuda-modern", ".h", ".cuh", ".sh", ""}),
        ):
            if not sub_dir.is_dir():
                continue
            for fp in sorted(sub_dir.rglob("*")):
                if not fp.is_file() or "__pycache__" in fp.parts:
                    continue
                if fp.parent == recipes_dir:
                    continue  # Recipe bodies already scanned below
                if fp.suffix in exts or fp.name.startswith("Dockerfile"):
                    scan_files.append(fp)
        for fp in scan_files:
            rel_s = fp.relative_to(skill_dir).as_posix()
            ftxt = fp.read_text(encoding="utf-8", errors="replace")
            for m in _PORTABILITY_FORBIDDEN_RE.finditer(ftxt):
                line_no = ftxt.count("\n", 0, m.start()) + 1
                portability_violations += 1
                errors.append(f"PORTABILITY_VIOLATION: `{rel_s}:{line_no}` matched forbidden token `{m.group(0)}`.")
                break
        for md in md_files:
            ftxt = md.read_text(encoding="utf-8", errors="replace")
            m = _PORTABILITY_FORBIDDEN_RE.search(ftxt)
            if m:
                line_no = ftxt.count("\n", 0, m.start()) + 1
                portability_violations += 1
                errors.append(f"PORTABILITY_VIOLATION: `references/recipes/{md.name}:{line_no}` matched forbidden token `{m.group(0)}`.")

    verdict_counts = Counter(r["verdict"] for r in indexed)
    source_counts = Counter(r["source"] for r in indexed)
    return {
        "kind": "kb_lint",
        "skill_dir": str(skill_dir),
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "indexed_recipes": len(indexed),
            "recipe_files": len(md_files),
            "verdicts": dict(verdict_counts),
            "sources": dict(source_counts),
            "broken_cross_links": broken_links,
            "banned_leak_hits": leak_hits,
            "structure_errors": structure_errors,
            "doc_count_mismatches": doc_count_mismatches,
            "portability_violations": portability_violations,
        },
    }

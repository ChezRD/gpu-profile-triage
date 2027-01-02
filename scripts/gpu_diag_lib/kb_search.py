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

# Symmetric pure hardware/CUDA/SASS domain synonym groups (auto-expanded bidirectionally, zero framework names)
_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("umma", "tcgen05", "sm_100", "sm100", "blackwell"),
    ("imma", "dp4a", "int8"),
    ("smem", "shared", "bank", "bc", "swizzle", "xor", "conflict"),
    ("ldgsts", "cp.async", "async"),
    ("tma", "utmaldg", "utmastg", "sm_90", "sm90", "hopper", "wgmma"),
    ("ex2", "exp2"),
    ("mufu", "sfu", "vq_mufu"),
    ("sm89", "sm_89", "ada"),
    ("sm120", "sm_120", "blackwell"),
    ("gdn", "deltanet", "wy", "recurrence"),
    ("ozaki", "ozaki-2", "ozaki-3", "mantissa", "crt", "coprime", "moduli", "modulo", "esc"),
    ("ldsm", "ldmatrix", "swizzle"),
    ("sts128", "sts.128", "bank", "swizzle"),
    ("spill", "stl", "ldl", "register"),
    ("pdl", "griddepcontrol", "prologue"),
    ("clc", "clusterlaunchcontrol", "work-stealing"),
    ("l2", "persisting", "flush", "cache"),
    ("e0m3", "omma", "sm_120", "int4", "scale_vec"),
    ("e3m4", "qmma", "sm_120", "int5", "int6", "fp8"),
    ("redux", "reduce_max_sync", "warp", "absmax"),
    ("f2ip", "f2i", "magic-bias"),
    ("i2fp", "i2f", "int_pipe"),
    ("swar", "lop3", "sub-byte", "unpack"),
    ("mxfp4", "e8m0", "e2m1", "prmt", "octave"),
    ("w4a8", "w2a4", "ldsm", "imma", "kscalek", "0x83b"),
    ("flatk16b", "flat", "zero-swizzle", "gemv", "imma", "ldsm"),
    ("fwht", "hadamard", "bar.sync", "butterfly"),
    ("nvrtc", "pch", "precompiled", "autotune"),
    ("raster", "group_m", "l2", "swizzle"),
    ("streamk", "stream-k", "wave", "merge", "divisor"),
    ("rcp", "mufu.rcp", "0x7ef311c2", "newton", "sfu"),
    ("rsq", "rsqrt", "mufu.rsq", "0x5f375a86", "sfu"),
    ("lg2", "log2", "mufu.lg2", "sfu"),
    ("tanh", "mufu.tanh", "silu", "sigmoid", "sfu"),
    ("vimnmx3", "fmnmx3", "clamp", "ffma2", "fadd2", "fmul2", "fp32x2"),
    ("numa", "ccx", "interleave", "dimm", "thermal", "offload"),
    ("skew", "router", "decaying", "belady", "route-sim", "lru", "heat", "moe"),
    ("pruning", "budgeting", "moe-spec", "coprune", "cold", "moe"),
    ("btrfs", "zstd", "nodatacow", "chattr", "o_direct", "nvme", "tmpfs"),
    ("p2p", "posted-write", "iommu", "acs", "all-reduce", "pcie"),
    ("mmproj", "vision", "vit", "lent-vram", "streaming"),
    ("nvfp4", "e2m1", "ue4m3", "two-limb", "limb"),
    ("v-skip", "sparsity", "softmax", "decode", "attention"),
    ("qjl", "turboquant", "polarquant", "fwht", "kv-cache"),
    ("batch-invariant", "determinism", "split_size", "split-kv", "ulp"),
    ("rescaling", "softmax", "conditional", "flashattention", "exp2"),
    ("piecewise", "cudagraph", "graph_pool", "execupdate", "buckets"),
    ("page-first", "layer-first", "hicache", "offload", "dma", "coalescing"),
    ("dbo", "tbo", "alltoall", "shared-expert", "overlap"),
    ("syncthreads", "syncwarp", "bar.sync", "bar.warp.sync", "its", "activemask", "divergence", "uniformity"),
    ("mbarrier", "try_wait", "parity", "expect_tx", "inval", "proxy"),
    ("synccheck", "racecheck", "sanitize", "hazard", "cp.async"),
    ("decoupled-lookback", "forward-progress", "coop", "grid.sync", "deadlock"),
    ("gpuverify", "faial", "weft", "scord", "iguard"),
    ("nv_mma_throughput", "mma_throughput", "cutlass", "sweepkernel", "nv_pure"),
    ("dsa", "indexer", "sparse-attention", "topk", "mqa"),
    ("kda", "mhc", "sinkhorn", "attn_res", "engram", "mtp", "zero-expert", "diffusion"),
    ("xe1", "xe2", "xmx", "dpas", "dpasw", "esimd", "sycl", "acm-g10", "bmg-g21"),
    ("slm", "grf", "xve", "simd8", "simd16", "ocloc", "ze_info", "igc"),
    ("slpc", "bcs0", "ccs0", "unitrace", "vtune", "xpu-smi", "i915", "hangcheck", "ev_both", "fused_eu_h2d", "bias_uncached", "retrymanager", "split_work_group_barrier"),
    ("cross-context", "cross-stream", "short-lock", "mapped-flag", "mem-06", "ctx-01", "ctx-02", "ctx-03", "ctx-04", "sync-18", "aux_stream", "raii-lease"),
)

_DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {}
for _sgrp in _SYNONYM_GROUPS:
    for _st in _sgrp:
        _prev = set(_DOMAIN_SYNONYMS.get(_st, ()))
        _prev.update(x for x in _sgrp if x != _st)
        _DOMAIN_SYNONYMS[_st] = tuple(sorted(_prev))

_VALID_VERDICTS = frozenset({"WIN", "CONDITIONAL", "ANTI"})
_VALID_SOURCES = frozenset({"core", "kb"})
_VALID_BACKENDS = frozenset({"cuda", "metal", "any", "rocm", "sycl", "vulkan", "cpu"})
_VALID_BOTTLENECKS = frozenset({
    "acceptance-rate",
    "accuracy-parity",
    "coherence-and-sync",
    "compile-support",
    "compute-bound",
    "deploy-footprint",
    "dispatch-fallback",
    "engine-contention",
    "epilogue-fusion",
    "host-sync",
    "interconnect-latency",
    "io-bandwidth",
    "kernel-selection",
    "launch-overhead",
    "measurement",
    "memory-bandwidth",
    "memory-capacity",
    "memory-latency",
    "mio-throttle",
    "occupancy",
    "quant-quality",
    "quantization",
    "redundant-recompute",
    "register-pressure",
    "scheduling",
    "smem-bank-conflict",
    "smem-capacity",
})

_PORTABILITY_FORBIDDEN_RE = re.compile(
    r"(?:/home/|/Users/)[A-Za-z0-9_.-]+/"
    r"|\b\x63inq\b"
    r"|\x63inq[-_]"
    r"|\bcargo\s+xtask\b",
    re.IGNORECASE,
)
_REQUIRED_BUNDLE_FILES = (
    "docker/Dockerfile.faial",
    "docker/Dockerfile.cuda-legacy",
    "docker/Dockerfile.cuda-modern",
    "docker/faial_shims/gpu_triage_cuda_shims.h",
    "templates/backends/cuda/arch_primitives.cuh",
    "templates/backends/cuda/skel_gemv_quant.cuh",
    "templates/backends/cuda/skel_norm_quant_epi.cuh",
    "templates/backends/cuda/skel_imma_gemm.cuh",
    "templates/backends/cuda/skel_attn_decode.cuh",
    "templates/backends/cuda/skel_moe_route.cuh",
    "templates/backends/cuda/skel_lm_head_screen.cuh",
)


def _required_bundle_files(skill_dir: Path) -> tuple[str, ...]:
    cfg_dir = skill_dir / "config"
    if not (cfg_dir / "docker_images.toml").is_file():
        return _REQUIRED_BUNDLE_FILES
    from .config_loader import load_docker_images_cfg
    out: list[str] = list(_REQUIRED_BUNDLE_FILES)
    imgs = (load_docker_images_cfg(cfg_dir).get("images") or {})
    for spec in imgs.values():
        df = str((spec or {}).get("dockerfile") or "").strip()
        if df:
            rel = f"docker/{df}" if not df.startswith("docker/") else df
            if rel not in out:
                out.append(rel)
        for extra in (spec or {}).get("extra_hash_paths") or ():
            ep = Path(str(extra))
            if (skill_dir / "docker" / ep).is_file():
                rel_e = f"docker/{ep.as_posix()}"
                if rel_e not in out:
                    out.append(rel_e)
    return tuple(out)

_BANNED_LEAK_RE = re.compile(
    r"\b(?:OPT_[A-Z0-9_]+|SGL_[A-Z0-9_]+|VLLM_[A-Z0-9_]+|MLX_[A-Z0-9_]+|TORCH_[A-Z0-9_]+|TRITON_[A-Z0-9_]+"
    r"|ARC_[A-Z0-9_]+|QWEN4_[A-Z0-9_]+|inferzero|runz|serverz|qwen4-a750|pf_2k|task-\d+"
    r"|sglang|vllm|pytorch|flashinfer|deepgemm|tensorrt-llm|trt-llm|inference-engine|runs/|task/|RESULT\.md)\b",
    re.IGNORECASE,
)
_RECIPE_LINK_RE = re.compile(r"\]\(((?:\.\./)*(?:recipes(?:-metal)?/(?:[a-z0-9-]+/)?)?[a-z0-9][a-z0-9._-]*\.md)\)")
_COUNT_DOC_RE = re.compile(
    r"(?:Total recipes:\s*\*\*(\d+)\*\*|\b(\d+)\s+(?:`?WIN`?/`?CONDITIONAL`?/`?ANTI`?\s+)?recipes\b)",
    re.IGNORECASE,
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
        if not s or s.startswith(("#", "|---", "```")):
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
    domain: str | None = None,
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
    dom_set = {d.strip().lower() for d in domain.split(",") if d.strip()} if domain else None
    if dom_set and ("all" in dom_set or "*" in dom_set):
        dom_set = None
    bn_targets = BOTTLENECK_ALIASES.get(bottleneck.lower(), {bottleneck.lower()}) if bottleneck else None

    docs: list[dict[str, Any]] = []
    df: Counter[str] = Counter()
    tot_meta = 0
    tot_hook = 0
    tot_body = 0

    for r in recipes:
        if dom_set and str(r.get("domain") or "").strip().lower() not in dom_set:
            continue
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

        # BM25F per-field counters and field lengths (Robertson & Zaragoza 2009)
        meta_toks = _tokenize(f"{r['id']} {r['op']} {r['bottleneck']}")
        hook_toks = _tokenize(r.get("hook", ""))
        body_toks = _tokenize(body)
        tf_meta = Counter(meta_toks)
        tf_hook = Counter(hook_toks)
        tf_body = Counter(body_toks)

        l_meta = max(1, len(meta_toks))
        l_hook = max(1, len(hook_toks))
        l_body = max(1, len(body_toks))
        tot_meta += l_meta
        tot_hook += l_hook
        tot_body += l_body
        for term in set(tf_meta) | set(tf_hook) | set(tf_body):
            df[term] += 1
        docs.append({
            "recipe": r,
            "tf_meta": tf_meta,
            "tf_hook": tf_hook,
            "tf_body": tf_body,
            "l_meta": l_meta,
            "l_hook": l_hook,
            "l_body": l_body,
            "body": body,
        })

    n_docs = len(docs)
    if n_docs == 0:
        return []
    avg_meta = max(1.0, tot_meta / n_docs)
    avg_hook = max(1.0, tot_hook / n_docs)
    avg_body = max(1.0, tot_body / n_docs)
    b_meta, b_hook, b_body = 0.4, 0.5, b
    w_meta, w_hook, w_body = 3.0, 2.0, 1.0
    orig_terms = {t for t, w in weighted_terms if w >= 0.9}

    scored: list[dict[str, Any]] = []
    for d in docs:
        score = 0.0
        matched: list[str] = []
        norm_meta = 1.0 - b_meta + b_meta * (d["l_meta"] / avg_meta)
        norm_hook = 1.0 - b_hook + b_hook * (d["l_hook"] / avg_hook)
        norm_body = 1.0 - b_body + b_body * (d["l_body"] / avg_body)
        tfm, tfh, tfb = d["tf_meta"], d["tf_hook"], d["tf_body"]
        for term, boost in weighted_terms:
            fm = tfm.get(term, 0)
            fh = tfh.get(term, 0)
            fb = tfb.get(term, 0)
            if fm == 0 and fh == 0 and fb == 0:
                continue
            tf_hat = (w_meta * fm / norm_meta) + (w_hook * fh / norm_hook) + (w_body * fb / norm_body)
            n_q = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            score += boost * idf * (tf_hat * (k1 + 1.0) / (tf_hat + k1))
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


_DUPE_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "only", "not", "are", "was", "were",
    "have", "has", "all", "per", "via", "use", "using", "than", "can", "must", "never", "always", "also",
    "each", "both", "one", "two", "more", "less", "zero", "cuda", "gpu", "kernel", "kernels", "sm_89", "sm89",
    "sm_80", "sm80", "nvcc", "ptx", "sass", "warp", "warps", "cta", "ctas", "us", "ms", "gb", "kb", "kib",
    "mib", "mb", "bytes", "byte", "bits", "bit", "verdict", "op", "bottleneck", "backend", "source", "hook",
    "mechanism", "math", "actionable", "rule", "verification", "falsifier", "pitfalls", "silicon", "probe",
    "rtx", "4060", "2535", "mhz", "avoid", "summary", "related", "recipes", "evidence", "confidence",
})
_DUPE_WORD_RE = re.compile(r"[a-z0-9_]+")
_DUPE_NUMHEX_RE = re.compile(r"\b\d+\.\d{2,}\b|0x[0-9a-fA-F]{4,}")


def _dupe_features(rid: str, hook: str, body: str) -> tuple[Counter[str], set[tuple[str, ...]], set[str]]:
    """Extract weighted token Counter, 5-word shingles, and specific decimal/hex claim fingerprints."""
    raw_body = _DUPE_WORD_RE.findall(body.lower())
    id_toks = [w for w in _DUPE_WORD_RE.findall(rid.replace("-", " ").lower()) if len(w) > 2 and w not in _DUPE_STOPWORDS]
    hk_toks = [w for w in _DUPE_WORD_RE.findall(hook.lower()) if len(w) > 2 and w not in _DUPE_STOPWORDS]
    bd_toks = [w for w in raw_body if len(w) > 2 and w not in _DUPE_STOPWORDS]
    tf = Counter(id_toks * 3 + hk_toks * 2 + bd_toks)
    shingles = {tuple(raw_body[i : i + 5]) for i in range(max(0, len(raw_body) - 4))}
    numhex = {m.group(0).lower() for m in _DUPE_NUMHEX_RE.finditer(body)}
    return tf, shingles, numhex


def detect_kb_duplicates(
    indexed: list[dict[str, Any]],
    *,
    hard_cosine: float = 0.50,
    warn_cosine: float = 0.42,
    hard_shingle: float = 0.25,
    candidate_path: Path | None = None,
) -> dict[str, Any]:
    """Pure-stdlib 3-signal duplicate detector (TF-IDF cosine + 5-word shingle containment + decimal/hex overlap)."""
    docs: list[dict[str, Any]] = []
    df: Counter[str] = Counter()
    for r in indexed:
        p_str = str(r.get("path") or "")
        body = Path(p_str).read_text(encoding="utf-8", errors="replace") if p_str and Path(p_str).is_file() else str(r.get("hook") or "")
        tf, shingles, numhex = _dupe_features(str(r["id"]), str(r.get("hook") or ""), body)
        for term in tf:
            df[term] += 1
        docs.append({
            "id": str(r["id"]),
            "op": str(r.get("op") or ""),
            "tf": tf,
            "shingles": shingles,
            "numhex": numhex,
        })

    cand_doc: dict[str, Any] | None = None
    if candidate_path is not None:
        cbody = candidate_path.read_text(encoding="utf-8", errors="replace")
        chook_m = re.search(r"^- \*\*Hook:\*\*\s*(.+)$", cbody, re.MULTILINE)
        cop_m = re.search(r"^- \*\*Op:\*\*\s*`?([^`\n]+)`?", cbody, re.MULTILINE)
        ctf, csh, cnh = _dupe_features(candidate_path.stem, chook_m.group(1).strip() if chook_m else "", cbody)
        for term in ctf:
            df[term] += 1
        cand_doc = {
            "id": candidate_path.stem,
            "op": cop_m.group(1).strip() if cop_m else "",
            "tf": ctf,
            "shingles": csh,
            "numhex": cnh,
        }

    n_docs = len(docs) + (1 if cand_doc is not None else 0)
    if n_docs < 2:
        return {"hard_duplicates": [], "near_duplicates": [], "candidate_matches": []}

    def _vec_norm(tf: Counter[str]) -> tuple[dict[str, float], float]:
        vec = {w: (1.0 + math.log(cnt)) * math.log((n_docs + 1.0) / (df[w] + 1.0)) for w, cnt in tf.items()}
        norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
        return vec, norm

    vecs = [_vec_norm(d["tf"]) for d in docs]

    def _pair_metrics(
        da: dict[str, Any], va: dict[str, float], na: float,
        db: dict[str, Any], vb: dict[str, float], nb: float,
    ) -> dict[str, Any]:
        dot = (
            sum(val * vb[w] for w, val in va.items() if w in vb)
            if len(va) <= len(vb)
            else sum(val * va[w] for w, val in vb.items() if w in va)
        )
        cos = dot / (na * nb)
        min_sh = min(len(da["shingles"]), len(db["shingles"]))
        shingle_cont = (len(da["shingles"] & db["shingles"]) / min_sh) if min_sh > 0 else 0.0
        shared_nh = sorted(da["numhex"] & db["numhex"])
        same_op = bool(da["op"] and da["op"] == db["op"])
        is_hard = (
            cos >= hard_cosine
            or shingle_cont >= hard_shingle
            or (cos >= 0.38 and len(shared_nh) >= 3)
        )
        is_near = (not is_hard) and (
            cos >= warn_cosine
            or shingle_cont >= 0.08
            or (cos >= 0.34 and len(shared_nh) >= 2)
        )
        return {
            "a": da["id"],
            "b": db["id"],
            "cosine": round(cos, 3),
            "shingle_containment": round(shingle_cont, 3),
            "shared_numhex_count": len(shared_nh),
            "shared_numhex_sample": shared_nh[:6],
            "same_op": same_op,
            "hard": is_hard,
            "near": is_near,
        }

    hard_dupes: list[dict[str, Any]] = []
    near_dupes: list[dict[str, Any]] = []
    cand_matches: list[dict[str, Any]] = []

    if cand_doc is not None:
        cvec, cnorm = _vec_norm(cand_doc["tf"])
        scored_c: list[dict[str, Any]] = []
        for d, (v, n) in zip(docs, vecs, strict=True):
            if d["id"] == cand_doc["id"]:
                continue
            m = _pair_metrics(cand_doc, cvec, cnorm, d, v, n)
            scored_c.append(m)
            if m["hard"]:
                hard_dupes.append(m)
            elif m["near"]:
                near_dupes.append(m)
        scored_c.sort(key=lambda x: (-x["cosine"], -x["shingle_containment"], -x["shared_numhex_count"]))
        cand_matches = scored_c[:5]
    else:
        for i in range(len(docs)):
            da = docs[i]
            va, na = vecs[i]
            for j in range(i + 1, len(docs)):
                db = docs[j]
                vb, nb = vecs[j]
                m = _pair_metrics(da, va, na, db, vb, nb)
                if m["hard"]:
                    hard_dupes.append(m)
                elif m["near"]:
                    near_dupes.append(m)

    hard_dupes.sort(key=lambda x: (-x["cosine"], -x["shingle_containment"], -x["shared_numhex_count"]))
    near_dupes.sort(key=lambda x: (-x["cosine"], -x["shingle_containment"], -x["shared_numhex_count"]))
    return {
        "hard_duplicates": hard_dupes,
        "near_duplicates": near_dupes,
        "candidate_matches": cand_matches,
    }


def lint_kb(
    skill_dir: Path,
    *,
    load_recipe_index_fn: Any,
    check_doc_counts: bool = True,
    check_portability: bool = True,
    check_dupes: bool = True,
    candidate_card: Path | None = None,
    hard_dupe_cosine: float = 0.50,
    warn_dupe_cosine: float = 0.42,
) -> dict[str, Any]:
    """Fail-closed KB integrity gate across recipes-index.md, all recipe cards, cross-links, leaks, and doc counts."""
    ref_dir = skill_dir / "references"
    index_json_path = ref_dir / "recipes-index.json"
    index_path = ref_dir / "recipes-index.md"
    recipes_dir = ref_dir / "recipes"
    metal_dir = ref_dir / "recipes-metal"

    errors: list[str] = []
    warnings: list[str] = []

    active_index = index_json_path if index_json_path.is_file() else index_path
    if not active_index.is_file():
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

    indexed = load_recipe_index_fn(active_index)
    md_files = sorted(recipes_dir.rglob("*.md"))
    if metal_dir.is_dir():
        md_files.extend(sorted(metal_dir.rglob("*.md")))
    domains_cfg: dict[str, Any] | None = None
    if (skill_dir / "config" / "kb_domains.toml").is_file():
        from .kb_index import expected_rel_path, load_kb_domains_cfg
        domains_cfg = load_kb_domains_cfg(skill_dir)
    valid_domains = set(domains_cfg["domains_order"]) if domains_cfg else set()
    file_ids: set[str] = set()
    stem_paths: dict[str, list[Path]] = {}
    for p in md_files:
        file_ids.add(p.stem)
        stem_paths.setdefault(p.stem, []).append(p)
    for stem, paths in sorted(stem_paths.items()):
        if len(paths) > 1:
            errors.append(
                f"DUPLICATE_RECIPE_FILE: `{stem}` exists in multiple recipe dirs ({', '.join(str(x) for x in paths)})."
            )
    if index_json_path.is_file() and index_path.is_file():
        md_rows = load_recipe_index_fn(index_path)
        md_seen: set[str] = set()
        for mr in md_rows:
            if mr["id"] in md_seen:
                errors.append(f"DUPLICATE_INDEX_ID: `{mr['id']}` appears multiple times in recipes-index.md.")
            md_seen.add(mr["id"])
        md_by_id = {r["id"]: r for r in md_rows}
        json_by_id = {r["id"]: r for r in indexed}
        if set(md_by_id) != set(json_by_id):
            errors.append(
                f"INDEX_SYNC_MISMATCH: recipes-index.json ({len(json_by_id)}) != recipes-index.md ({len(md_by_id)})"
            )
        else:
            for rid_s, jr in sorted(json_by_id.items()):
                mr = md_by_id[rid_s]
                for col_s in ("op", "bottleneck", "backend", "verdict", "source", "rel_path", "hook"):
                    if str(jr.get(col_s) or "").strip() != str(mr.get(col_s) or "").strip():
                        errors.append(
                            f"INDEX_METADATA_DRIFT: `{rid_s}.{col_s}` differs between recipes-index.json ({jr.get(col_s)!r}) and recipes-index.md ({mr.get(col_s)!r})."
                        )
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
            errors.append(f"INDEX_MISSING_FILE: `{rid}` is listed in index but target `.md` does not exist.")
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
        elif r["bottleneck"].strip().lower() not in _VALID_BOTTLENECKS:
            errors.append(f"INVALID_BOTTLENECK: `{rid}` has non-canonical bottleneck `{r['bottleneck']}`.")
        rel_p = str(r.get("rel_path") or "")
        is_metal_dir = rel_p.startswith("recipes-metal/")
        is_metal_only = set(be_parts) == {"metal"}
        if is_metal_dir and "metal" not in be_parts:
            errors.append(f"METAL_DIR_MISMATCH: `{rid}` lives in `recipes-metal/` but backend is `{r['backend']}`.")
        elif not is_metal_dir and is_metal_only:
            errors.append(f"METAL_DIR_MISMATCH: `{rid}` is Metal-only (`backend=metal`) but lives outside `recipes-metal/`.")
        if domains_cfg is not None:
            dom = str(r.get("domain") or "").strip()
            if not dom or dom not in valid_domains:
                errors.append(f"INVALID_DOMAIN: `{rid}` has invalid/missing domain `{dom}` (expected {sorted(valid_domains)}).")
            else:
                exp_rel = expected_rel_path(rid, dom, domains_cfg)
                if rel_p != exp_rel:
                    errors.append(
                        f"DOMAIN_DIR_MISMATCH: `{rid}` has domain `{dom}` so expected rel_path `{exp_rel}`, got `{rel_p}`."
                    )
        for ti, trig in enumerate(r.get("triggers") or ()):
            pat = str((trig or {}).get("pattern") or "")
            if pat:
                try:
                    re.compile(pat)
                except re.error as exc:
                    errors.append(f"INVALID_TRIGGER_REGEX: `{rid}.triggers[{ti}]` pattern `{pat}` failed to compile: {exc}")
        for col in ("op", "bottleneck", "backend", "verdict", "hook"):
            m = _BANNED_LEAK_RE.search(r[col])
            if m:
                errors.append(f"BANNED_LEAK_INDEX: `{rid}.{col}` matched forbidden token `{m.group(0)}`.")

    if dup_ids:
        errors.append(f"DUPLICATE_IDS: duplicate recipe IDs in recipes index: {sorted(set(dup_ids))}")

    orphans = sorted(file_ids - indexed_ids)
    if orphans:
        errors.append(f"ORPHAN_RECIPE_FILES: {len(orphans)} `.md` file(s) not listed in recipes index: {orphans[:10]}")

    missing_files = sorted(indexed_ids - file_ids)
    if missing_files:
        errors.append(f"UNBACKED_INDEX_ROWS: {len(missing_files)} indexed ID(s) have no `.md` file: {missing_files[:10]}")

    broken_links = 0
    leak_hits = 0
    structure_errors = 0
    portability_violations = 0

    for md in md_files:
        txt = md.read_text(encoding="utf-8", errors="replace")
        rel_md = md.relative_to(skill_dir).as_posix()
        has_hdr = bool(re.search(r"^#\s+\S+", txt, re.MULTILINE) or re.search(r"^---\s*\n(?:[^\n]*\n)*?id:\s*\S+", txt))
        if not has_hdr:
            structure_errors += 1
            errors.append(f"MISSING_TITLE: `{rel_md}` lacks `# Title` heading or YAML `id:` frontmatter.")
        if not re.search(r"^##\s+.*(?:Mechanism|Rule|Actionable)", txt, re.MULTILINE | re.IGNORECASE):
            structure_errors += 1
            errors.append(f"MISSING_SECTIONS: `{rel_md}` lacks required `## Mechanism` / `## Actionable Rule` heading.")

        # Check all recipe markdown links resolve relative to the linking card's directory
        for lm in _RECIPE_LINK_RE.finditer(txt):
            link_rel = lm.group(1)
            resolved_target = (md.parent / link_rel).resolve()
            if not resolved_target.is_file():
                broken_links += 1
                errors.append(f"BROKEN_CROSS_LINK: `{rel_md}` links to nonexistent relative path `{link_rel}`.")

        # Check full file body prose (excluding the card's own ID header) for forbidden engine/repo/flag leaks
        prose = re.sub(rf"^(?:id:\s*|#\s*`?){re.escape(md.stem)}`?\s*$", "", txt, flags=re.MULTILINE)
        bm = _BANNED_LEAK_RE.search(prose)
        if bm:
            leak_hits += 1
            errors.append(f"BANNED_LEAK_BODY: `{rel_md}` contains forbidden token `{bm.group(0)}`.")

        if check_portability:
            pm = _PORTABILITY_FORBIDDEN_RE.search(txt)
            if pm:
                line_no = txt.count("\n", 0, pm.start()) + 1
                portability_violations += 1
                errors.append(f"PORTABILITY_VIOLATION: `{rel_md}:{line_no}` matched forbidden token `{pm.group(0)}`.")

    # Verify documented recipe counts stay in sync across skill docs
    expected_n = len(md_files)
    doc_count_mismatches = 0
    if domains_cfg is not None:
        dom_idx_dir = ref_dir / str(domains_cfg.get("domains_index_dir") or "kb-domains")
        if not (dom_idx_dir / "README.md").is_file():
            errors.append(f"MISSING_DOMAIN_INDEX: `{dom_idx_dir.relative_to(skill_dir).as_posix()}/README.md` missing (run `gpu_diag.py kb-reindex`).")
        for dname in domains_cfg["domains_order"]:
            if not (dom_idx_dir / f"{dname}.md").is_file():
                errors.append(f"MISSING_DOMAIN_INDEX: `{dom_idx_dir.relative_to(skill_dir).as_posix()}/{dname}.md` missing (run `gpu_diag.py kb-reindex`).")
    if check_doc_counts:
        doc_rels = ["SKILL.md", "references/recipes-index.md", "references/gpu-autonomy-and-levers.md"]
        if domains_cfg is not None:
            doc_rels.append(f"references/{domains_cfg.get('domains_index_dir') or 'kb-domains'}/README.md")
        for doc_rel in doc_rels:
            dp = skill_dir / doc_rel
            if not dp.is_file():
                continue
            dtxt = dp.read_text(encoding="utf-8", errors="replace")
            for cm in _COUNT_DOC_RE.finditer(dtxt):
                found_n = int(cm.group(1) or cm.group(2))
                if found_n >= 10 and found_n != expected_n:
                    doc_count_mismatches += 1
                    errors.append(
                        f"DOC_COUNT_MISMATCH: `{doc_rel}` claims `{cm.group(0)}` (expected {expected_n})."
                    )

    if check_portability:
        for req_rel in _required_bundle_files(skill_dir):
            if not (skill_dir / req_rel).is_file():
                portability_violations += 1
                errors.append(f"MISSING_BUNDLE_FILE: required self-contained asset `{req_rel}` is missing.")
        scan_files: list[Path] = []
        for top_f in ("SKILL.md", "README.md"):
            p = skill_dir / top_f
            if p.is_file():
                scan_files.append(p)
        for sub_dir, exts in (
            (ref_dir, {".md", ".json"}),
            (skill_dir / "scripts", {".py"}),
            (skill_dir / "templates", {".cu", ".cuh", ".h", ".hpp"}),
            (skill_dir / "docker", {".faial", ".cuda-legacy", ".cuda-modern", ".h", ".cuh", ".sh", ".patch", ""}),
        ):
            if not sub_dir.is_dir():
                continue
            for fp in sorted(sub_dir.rglob("*")):
                if not fp.is_file() or "__pycache__" in fp.parts:
                    continue
                if fp.is_relative_to(recipes_dir) or (metal_dir.is_dir() and fp.is_relative_to(metal_dir)):
                    continue  # Recipe bodies already scanned in single pass above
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

    dupe_report: dict[str, Any] = {"hard_duplicates": [], "near_duplicates": [], "candidate_matches": []}
    if check_dupes or candidate_card is not None:
        if candidate_card is not None and not candidate_card.is_file():
            errors.append(f"MISSING_CANDIDATE_CARD: `{candidate_card}` does not exist.")
        else:
            dupe_report = detect_kb_duplicates(
                indexed,
                hard_cosine=hard_dupe_cosine,
                warn_cosine=warn_dupe_cosine,
                candidate_path=candidate_card,
            )
            for hd in dupe_report["hard_duplicates"]:
                errors.append(
                    f"DUPLICATE_KB_RECIPE: `{hd['a']}` <-> `{hd['b']}` "
                    f"(cos={hd['cosine']}, 5gram={hd['shingle_containment']}, shared_numhex={hd['shared_numhex_count']}) "
                    "-> merge into one canonical recipe card instead of duplicating."
                )
            for nd in dupe_report["near_duplicates"][:20]:
                warnings.append(
                    f"NEAR_DUPLICATE_KB_RECIPE: `{nd['a']}` <-> `{nd['b']}` "
                    f"(cos={nd['cosine']}, 5gram={nd['shingle_containment']}, shared_numhex={nd['shared_numhex_count']}, same_op={nd['same_op']})"
                )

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
        "duplicate_audit": dupe_report,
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
            "hard_duplicates": len(dupe_report["hard_duplicates"]),
            "near_duplicates": len(dupe_report["near_duplicates"]),
        },
    }

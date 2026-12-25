"""Deterministic diagnosis-to-KB recipe routing and canonical bottleneck matching."""
from __future__ import annotations

import json
import re
from typing import Any

from .kb_affinity_rules import (
    BOTTLENECK_ALIASES,
    OP_ARCHITECTURAL_RECIPES,
    PYTORCH_ONLY_RE,
    _AFFINITY_RULES,
)

def expand_bottlenecks(bns: set[str]) -> set[str]:
    expanded: set[str] = set()
    for b in bns:
        bl = b.strip().lower()
        if not bl:
            continue
        expanded.add(bl)
        expanded.update(BOTTLENECK_ALIASES.get(bl, ()))
    return expanded


def infer_finding_targets(finding: dict[str, Any]) -> tuple[set[str], set[str], set[str]]:
    cat = str(finding.get("category") or "").upper()
    title = str(finding.get("title") or "")
    ev_blob = json.dumps(finding.get("evidence") or {}, ensure_ascii=False)
    blob = f"{cat} {title} {ev_blob}".lower()

    ops: set[str] = set()
    bns: set[str] = set()
    kws: set[str] = set()

    # Category-driven bottlenecks & ops (canonical taxonomy + high-precision routing)
    if cat == "NSYS_GPU_AUTONOMY":
        ops.add("e2e.pipeline")
        bns.update({"host-sync", "launch-overhead"})
        kws.update({"graph", "while", "sync", "idle", "h2d", "d2h", "ring"})
    elif cat == "AUDIT_HOST_POLLING_LOOP":
        ops.add("e2e.pipeline")
        bns.update({"host-sync", "launch-overhead"})
        kws.update({"usleep", "poll", "sync", "graph", "ring", "while", "wake"})
    elif cat == "NSYS_GPU_IDLE":
        ops.add("e2e.pipeline")
        if "cudamalloc" in blob or "cudafree" in blob:
            bns.update({"deploy-footprint", "memory-capacity", "host-sync"})
            kws.update({"alloc", "buffer", "recycle", "defrag", "empty_cache", "vram"})
        elif "synchronize" in blob or "memcpy" in blob or "post_drain" in blob:
            bns.update({"host-sync", "scheduling"})
            kws.update({"drain", "prestage", "overlap", "sync", "graph", "ring"})
        elif "graphlaunch" in blob:
            bns.update({"launch-overhead", "host-sync"})
            kws.update({"graph", "megagraph", "boundary", "while", "hoist"})
        else:
            bns.update({"host-sync", "launch-overhead"})
            kws.update({"graph", "sync", "idle", "launch"})
    elif cat == "NSYS_PCIE_MEMCPY":
        ops.add("e2e.pipeline")
        bns.update({"host-sync", "memory-bandwidth", "memory-latency"})
        kws.update({"pageable", "pinned", "dma", "h2d", "d2h", "graph", "pcie"})
    elif cat.startswith("NSYS_GRAPH_KERNELS_HIDDEN"):
        ops.add("e2e.pipeline")
        bns.update({"measurement", "host-sync"})
    elif cat in ("NSYS_BIMODAL_REGIME_DETECTED", "NSYS_CV_GATE_FAILED"):
        ops.add("e2e.pipeline")
        bns.add("measurement")
        kws.update({"bimodal", "latching", "telemetry", "clock", "variance", "spread"})
    elif cat.startswith("NSYS_ALLOC_IN_HOT"):
        ops.add("e2e.pipeline")
        bns.update({"deploy-footprint", "memory-capacity", "host-sync", "memory-bandwidth"})
        kws.update({"alloc", "recycle", "defrag", "empty_cache", "buffer", "vram", "memset", "fillfunctor", "zero"})
    elif cat.startswith("NSYS_STAGING_PAGEABLE"):
        ops.add("e2e.pipeline")
        bns.add("host-sync")
        kws.update({"pageable", "pinned", "dma", "h2d", "d2h"})
    elif cat.startswith("NSYS_TINY_GRID_GLUE"):
        ops.update({"e2e.pipeline", "rmsnorm", "elementwise.epilogue"})
        bns.update({"launch-overhead", "occupancy"})
        kws.update({"glue", "tiny", "grid", "fuse", "graph", "boundary"})
    elif cat == "NSYS_LONG_TAIL_KERNELS":
        ops.update({"e2e.pipeline", "rmsnorm", "elementwise.epilogue"})
        bns.update({"launch-overhead", "occupancy"})
    elif cat == "AUDIT_SPILL" or "spill_bound" in blob or "local_mem_spill" in blob:
        ops.update({"cuda.kernel", "gemm.projection"})
        bns.update({"register-pressure", "occupancy"})
        kws.update({"spill", "stack", "register", "single-buffer", "hmma"})
    elif (
        cat in ("AUDIT_FP_BUFFERS", "AUDIT_BANNED")
        or cat.startswith(("AUDIT_FP_MAT_", "AUDIT_FP_BITCAST_"))
        or cat == "NSYS_FP_MATERIALIZATION_IN_TRACE"
        or "mutable_half" in blob
        or "mutable_float" in blob
        or "fp16out" in blob
        or "fp_pipeline_violation" in blob
    ):
        ops.update({"elementwise.epilogue", "rmsnorm", "gemm.projection"})
        bns.update({"memory-bandwidth", "accuracy-parity", "compute-bound"})
        kws.update({
            "epilogue", "fuse", "int8", "int32", "smem", "half", "imma", "ozaki",
            "prmt", "lop3", "dp4a", "ternary", "hadamard", "fwht", "magic",
        })
        if cat == "AUDIT_FP_MAT_SMEM_FLOAT_TILE":
            bns.add("smem-capacity")
            ops.update({"gdn.prefill", "linear_attention.recurrent_state", "cuda.kernel"})
            kws.update({"wy", "tri", "pad", "smem"})
    elif cat == "AUDIT_SFU_MUFU_OFFLOAD":
        ops.update({"sfu-math", "elementwise.epilogue", "cuda.kernel"})
        bns.update({"compute-bound", "epilogue-fusion"})
        kws.update({"mufu", "sfu", "ex2", "rcp", "rsq", "f2i", "i2f", "tanh", "cody", "magic"})
    elif cat == "AUDIT_IMAD_WIDE_HI":
        ops.update({"elementwise.epilogue", "cuda.kernel"})
        bns.add("compute-bound")
        kws.update({"imad", "ffma", "wide", "hi", "cycle", "int-pipe"})
    elif cat == "AUDIT_DEAD_CODE":
        ops.update({"campaign.method", "kernel.hygiene"})
        bns.update({"measurement", "dispatch-fallback"})
        kws.update({"dead", "revert"})

    # Offload / lookup / paged PCIe domain boosts inside system categories (never match SFU/MUFU offload!)
    if cat != "AUDIT_SFU_MUFU_OFFLOAD" and re.search(
        r"(?:moe|expert|cpu|pcie|weight|kv).{0,20}offload|prefetch|deadline|nvme|\blru\b|engram|ngram|lookup",
        blob,
    ):
        ops.update({"moe.offload", "embedding.lookup", "decode.speculative-draft"})
        bns.update({"memory-capacity", "memory-latency", "scheduling"})
        kws.update({"offload", "prefetch", "deadline", "nvme", "expert", "lookup", "window", "pcie"})

    # Measurement / telemetry / silent host spill / mixed-quant fallback triggers
    if re.search(r"bimodal|in_process|telemetry|throttle_status|clocks_event_reasons|power_cap|\bocp\b|l2_flush|cold.?l2|warm.?l2|cache.?control|memory.?sol|sm.?busy|warmup.*bucket|truncat.*log", blob):
        ops.update({"campaign.method", "profiling.methodology"})
        bns.add("measurement")
        kws.update({"bimodal", "telemetry", "ncu", "sol", "l2", "flush", "warmup"})
    if re.search(r"\bgtt\b|shared_memory.*spill|ram.*spill|vram.*spill|\bubatch\b|igpu|device_index|root_port|userptr", blob):
        ops.update({"e2e.pipeline", "moe.activation"})
        bns.update({"memory-capacity", "scheduling"})
        kws.update({"gtt", "vram", "ubatch", "pcie", "spill"})
    if re.search(r"iq1|iq2|iq3|nonuniform.*pack|dequant.*f16|fp16_fallback|missing_kernel|tcgen05|sm_?120", blob):
        bns.add("kernel-selection")
        kws.update({"iq2", "iq3", "fallback", "tcgen05", "sm_120"})
    if re.search(r"stream.?0|default.?stream|streamcaptureimplicit|sanitize|racecheck|initcheck|synccheck|multimem|\bnvls\b", blob):
        ops.update({"e2e.pipeline", "cuda.kernel"})
        bns.add("coherence-and-sync")
        kws.update({"stream", "sync", "sanitize", "racecheck", "initcheck", "multimem"})

    # NCU / NSYS / Faial kernel-level pattern signals
    if "tile_quantization_suspect" in blob:
        ops.update({"gemm.projection", "attention.sdpa"})
        bns.update({"occupancy", "tile-quantization"})
        kws.update({"tile-quantization", "tile", "bm32", "bm64", "downshape", "occupancy", "waves"})
    if "ncu_tiny_first_launch_suspect" in blob:
        ops.update({"campaign.method", "e2e.pipeline"})
        bns.add("measurement")
        kws.update({"launch", "warmup", "ceiling", "first"})
    if "l2_reuse_dominant" in blob:
        ops.add("gemm.projection")
        bns.add("memory-bandwidth")
        kws.update({"l2", "reuse", "evict", "ldg", "residency"})
    if "sfu_or_epilogue_bound" in blob:
        ops.update({"gemm.projection", "elementwise.epilogue"})
        if re.search(r"attn|flash|sdpa|softmax|prefill", blob):
            ops.add("attention.prefill")
        bns.add("compute-bound")
        kws.update({"epilogue", "tanh", "silu", "transcendental", "sass", "exp2", "mufu", "softmax", "rebase", "magic", "i2f"})
    if "large_grid_launch_boundary" in blob:
        ops.add("e2e.pipeline")
        bns.add("launch-overhead")
        kws.update({"boundary", "grid", "producer", "fuse"})
    if re.search(r"smem_bank_conflicts|bank_conflict|uncoalescedsharedaccess|shared_excessive|shared_op_st|shared_op_ld|audit_smem_byte_wide_access|sh_exc|ldgsts", blob):
        ops.add("cuda.kernel")
        bns.add("smem-bank-conflict")
        kws.update({"bank", "swizzle", "faial-bc", "smem", "sts.128", "ldsm", "pad", "cp.async", "ldgsts", "lds.s8", "transpose", "scan"})
    if "mio_throttled" in blob or "mio_throttle" in blob:
        ops.add("cuda.kernel")
        bns.add("mio-throttle")
        kws.update({"mio", "cp.async", "ldsm", "shfl", "lds", "prmt", "mufu"})
    if "sm_starved" in blob or "partial_wave" in blob:
        bns.update({"occupancy", "scheduling"})
        kws.update({"grid", "split-k", "split-kv", "wave", "makespan", "bn"})
    if "memory_bw_bound" in blob:
        bns.add("memory-bandwidth")
        kws.update({"bandwidth", "roofline", "bytes", "quant", "reuse"})
    if "memory_latency_bound" in blob:
        bns.update({"memory-latency", "occupancy"})
        kws.update({"latency", "prefetch", "warp", "occupancy", "planar"})
    if "uncoalesced_global" in blob or "sparse_global_st" in blob or "faial_cost_ua_uncoalesced" in blob:
        ops.add("cuda.kernel")
        if re.search(r"attn|attention|bmma|split|merge|kv_", blob):
            ops.add("attention.decode")
        if re.search(r"dp4a|q8_1|mmvq|gemv|pascal", blob):
            ops.add("gemm.projection")
        bns.update({"memory-bandwidth", "memory-latency", "smem-bank-conflict"})
        kws.update({"coalesc", "faial-cost", "ldg", "split-kv", "merge", "soa", "planar", "q8_1"})
    if "barrier_bound" in blob or "short_scoreboard" in blob:
        bns.update({"coherence-and-sync", "memory-latency", "launch-overhead", "smem-bank-conflict", "mio-throttle"})
        kws.update({"barrier", "register", "smem", "cctl", "gsync", "conditional", "shfl", "mufu", "f2i", "i2f"})
    if re.search(r"\batoms\b|atomicmin|atomicadd|atomicexch|coheren|match_any", blob):
        bns.add("coherence-and-sync")
        kws.update({"atomic", "match", "warp", "coherent", "coalesce"})
    if "compute_no_tensor_cores" in blob:
        bns.update({"compute-bound", "kernel-selection"})
        kws.update({"imma", "tensor", "mma", "fp8", "e4m3", "bit-placement", "dequant", "gqa", "dp4a", "prmt", "ternary", "hmma", "qmma", "nvfp4", "mxfp4", "fp22"})
    if "occupancy_gap" in blob:
        bns.update({"occupancy", "smem-capacity", "register-pressure"})
        kws.update({"occupancy", "register", "cta", "smem", "stages", "carveout", "cp.async"})
    if "ungraphed_host_launch" in blob:
        ops.add("e2e.pipeline")
        bns.update({"launch-overhead", "host-sync"})
        kws.update({"graph", "capture", "launch"})

    # Kernel / operator name inference
    if re.search(r"attn|attention|sdpa|flash|kv_cache|kv_store|kv_decode|split_?kv", blob):
        ops.update({"attention.decode", "attention.prefill", "attention.sdpa", "kv-cache", "kv_cache.write"})
        kws.update({"kv", "attention", "sdpa", "split-kv", "softmax"})
    if re.search(r"gemm|gemv|proj|linear|matmul|lm_head|head_|ffn|mlp|swiglu|geglu|gate_up|down|imma|u4s4|s4s4|ternary|trellis|dp4a|bmma|mxfp4|nvfp4", blob):
        ops.update({"gemm.projection", "elementwise.epilogue", "mlp.activation", "cuda.kernel"})
        kws.update({"gemm", "gemv", "epilogue", "head", "argmax"})
    if re.search(r"\bgdn\b|gdn_|ssm|mamba|conv1d|kda|recur|delta_?net|linear_?attn|\bwy\b|kkt_solve|ozaki", blob):
        ops.update({"gdn.recurrent", "gdn.prefill", "linear_attention.recurrent_state", "linear_attention.prefill", "linear_attention.recurrent"})
        kws.update({"gdn", "state", "rollback", "ozaki", "wy"})
    if re.search(r"\bmoe\b|expert|router|\broute\b", blob):
        ops.update({"moe.grouped-gemm", "moe.combine", "moe.activation", "moe.offload"})
        kws.update({"moe", "expert", "grouped", "offload"})
    if re.search(r"birkhoff|sinkhorn|\bmhc\b|hyper.?connection", blob):
        ops.update({"residual.hyper_connection", "rmsnorm.residual_fused"})
        kws.update({"birkhoff", "sinkhorn", "mhc", "warp", "shfl"})
    if re.search(r"engram|ngram|lookup_table|conditional_memory", blob):
        ops.update({"embedding.lookup", "e2e.pipeline"})
        kws.update({"lookup", "ngram", "prefetch", "deadline"})
    if re.search(r"rms|layernorm|layer_norm|welford|norm|fwht|hadamard|resadd|residual", blob):
        ops.update({"rmsnorm", "rmsnorm+rope", "rmsnorm.residual_fused"})
        kws.update({"norm", "residual", "fwht", "hadamard", "welford", "variance"})
    if re.search(r"\brope\b|rotary", blob):
        ops.update({"rope", "rmsnorm+rope"})
        kws.update({"rope", "rotary"})
    if re.search(r"speculat|draft|verify|tree_|mtp|suffix|pld|\btau\b|temp=0|looped", blob):
        ops.update({
            "decode.speculative-verification", "decode.speculative-draft",
            "decode.speculative-schedule", "speculative.verify", "speculative.draft",
            "speculative.prompt_lookup",
        })
        bns.add("scheduling")
        kws.update({"speculative", "draft", "verify", "tree", "vocab", "rollback"})

    if not bns and cat == "NSYS_KERNEL":
        bns.update({"memory-bandwidth", "compute-bound", "launch-overhead"})
    return ops, bns, kws



def classify_kernel_op(kernel_name: str) -> str | None:
    """Classify a GPU kernel short name into a canonical architectural op class for KB auto-binding."""
    s = str(kernel_name or "").lower()
    if not s:
        return None
    if re.search(r"(?:split_?kv|attn|attention|kv_).*(?:reduce|merge)|(?:reduce|merge).*(?:split_?kv|attn|attention|kv_)", s):
        return "attention.reduce"
    if re.search(r"lm_head|unembed|argmax|vocab|logits?", s):
        return "lm_head"
    if re.search(r"attn|attention|split_?kv|sdpa|flash_?attn|kv_(?:decode|verify|cache|score|select|gqa)", s):
        return "attention.verify"
    if re.search(r"\bgdn\b|gdn_|ssm|mamba|conv1d|recur|state_?space|delta_?net|linear_?attn|wy_|kkt_solve", s):
        return "ssm.gdn"
    if re.search(r"gemm|gemv|imma|hmma|dp4a|q4_k|q6_k|q8_0|w8a8|w4a8|mxfp4|nvfp4|moe|ffn|mlp|proj|linear|matmul|quant", s):
        return "gemm.quant"
    return None


def build_hot_op_checklists(
    findings: list[dict[str, Any]],
    recipes: list[dict[str, str]],
    *,
    backend: str = "cuda",
    framework: str = "native",
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Classify top-K hot kernel findings by op and guarantee >=1 WIN + >=1 ANTI KB recipe per hot op."""
    by_id = {r["id"]: r for r in recipes if _backend_matches(r["backend"], backend)}
    kernel_findings = [
        f for f in findings
        if str(f.get("category") or "").startswith(("NSYS_KERNEL", "NCU_"))
    ]
    kernel_findings.sort(key=lambda f: (-float(f.get("impact_ms") or 0.0), str(f.get("id") or "")))

    op_groups: dict[str, dict[str, Any]] = {}
    for f in kernel_findings[: max(1, top_k)]:
        ev = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
        kname = str(ev.get("short_name") or ev.get("kernel") or f.get("title") or "")
        op = str(f.get("op_class") or "") or classify_kernel_op(kname)
        if not op or op not in OP_ARCHITECTURAL_RECIPES:
            continue
        grp = op_groups.setdefault(op, {"op": op, "total_impact_ms": 0.0, "kernels": [], "findings": []})
        grp["total_impact_ms"] = round(grp["total_impact_ms"] + float(f.get("impact_ms") or 0.0), 3)
        if kname and kname not in grp["kernels"]:
            grp["kernels"].append(kname[:72])
        fid = str(f.get("id") or "")
        if fid and fid not in grp["findings"]:
            grp["findings"].append(fid)

    checklists: list[dict[str, Any]] = []
    for op, grp in sorted(op_groups.items(), key=lambda kv: (-kv[1]["total_impact_ms"], kv[0])):
        spec = OP_ARCHITECTURAL_RECIPES[op]
        win_recs = []
        for rid in spec["win"]:
            r = by_id.get(rid)
            if r is not None:
                win_recs.append({"id": r["id"], "verdict": r["verdict"], "hook": r["hook"][:200]})
        anti_recs = []
        for rid in spec["anti"]:
            r = by_id.get(rid)
            if r is not None:
                anti_recs.append({"id": r["id"], "verdict": r["verdict"], "hook": r["hook"][:200]})
        if not win_recs or not anti_recs:
            continue
        checklists.append({
            "op": op,
            "total_impact_ms": grp["total_impact_ms"],
            "kernels": grp["kernels"][:4],
            "findings": grp["findings"][:6],
            "win_recipes": win_recs,
            "anti_recipes": anti_recs,
        })
    return checklists


def _affinity_bonuses(finding: dict[str, Any]) -> dict[str, int]:
    cat = str(finding.get("category") or "").upper()
    title = str(finding.get("title") or "")
    ev_blob = json.dumps(finding.get("evidence") or {}, ensure_ascii=False)
    blob = f"{cat} {title} {ev_blob}".lower()
    bonuses: dict[str, int] = {}
    for rx, req_cats, mapping in _AFFINITY_RULES:
        if req_cats and not any(cat.startswith(c) for c in req_cats):
            continue
        if rx.search(blob):
            for rid, pts in mapping.items():
                bonuses[rid] = max(bonuses.get(rid, 0), pts)
    return bonuses


def _backend_matches(recipe_backend: str, target: str) -> bool:
    t = target.strip().lower()
    if t in ("", "all", "*"):
        return True
    parts = {p.strip().lower() for p in recipe_backend.split(",") if p.strip()}
    if "any" in parts:
        return True
    return t in parts


_SPECULATIVE_FINDING_RE = re.compile(r"(?:^|[\W_])(?:speculat|draft)", re.I)
_MOE_OFFLOAD_FINDING_RE = re.compile(
    r"(?:^|[\W_])(?:moe|expert|(?<!mufu_)(?<!sfu_)offload|pcie|numa|h2d|d2h|nvme)(?:$|[\W_])",
    re.I,
)


def recommend_for_finding(
    finding: dict[str, Any],
    recipes: list[dict[str, str]],
    *,
    backend: str = "cuda",
    framework: str = "all",
    max_try: int = 3,
    max_anti: int = 2,
) -> dict[str, Any]:
    ops, bns, kws = infer_finding_targets(finding)
    expanded_bns = expand_bottlenecks(bns)
    affinity = _affinity_bonuses(finding)

    cat_u = str(finding.get("category") or "").upper()
    ev_f = finding.get("evidence") if isinstance(finding.get("evidence"), dict) else {}
    kname_f = str(ev_f.get("short_name") or ev_f.get("kernel") or "")
    op_cls = str(finding.get("op_class") or "") or (classify_kernel_op(kname_f) or "")
    find_blob_l = f"{finding.get('title') or ''} {kname_f}".lower()
    is_kernel_microarch = cat_u.startswith(("NCU_", "FAIAL_", "HYGIENE_", "PTXAS_")) or bool(op_cls)
    mentions_spec = bool(_SPECULATIVE_FINDING_RE.search(find_blob_l))
    mentions_moe_offload = bool(_MOE_OFFLOAD_FINDING_RE.search(find_blob_l))

    scored_try: list[tuple[int, int, dict[str, str]]] = []
    scored_anti: list[tuple[int, int, dict[str, str]]] = []
    fw = framework.strip().lower()

    for r in recipes:
        if not _backend_matches(r["backend"], backend):
            continue
        r_blob = f"{r['id']} {r['hook']}".lower()
        if fw == "native" and r["source"] != "core" and PYTORCH_ONLY_RE.search(r_blob):
            continue
        r_op = r["op"].lower()
        # Prevent cross-domain pollution via KB schema `op`: never suggest system-level speculative-decoding
        # or MoE PCIe/CPU offload recipes for unrelated kernel-level microarch findings.
        if is_kernel_microarch and not mentions_spec and ("speculative" in r_op):
            continue
        if is_kernel_microarch and not mentions_moe_offload and r_op == "moe.offload":
            continue
        score = 0
        r_bn = r["bottleneck"].lower()
        if r_bn in expanded_bns:
            score += 4
        elif any(b in r_bn or r_bn in b for b in expanded_bns):
            score += 2
        if r_op in ops:
            score += 4
        elif any(o.split(".")[0] == r_op.split(".")[0] for o in ops):
            score += 2
        aff_pts = affinity.get(r["id"], 0)
        if score == 0 and aff_pts == 0:
            continue
        score += aff_pts
        kw_hits = sum(1 for kw in kws if kw in r_blob)
        score += min(6, kw_hits * 2)
        if r["source"] == "core" and backend.lower() in ("cuda", "all"):
            score += 1
        if score < 4:
            continue
        pref = 0 if r["verdict"] == "WIN" else 1
        compact = {
            "id": r["id"],
            "verdict": r["verdict"],
            "op": r["op"],
            "bottleneck": r["bottleneck"],
            "source": r["source"],
            "path": r.get("path", ""),
            "score": score,
            "hook": r["hook"][:220],
        }
        if r["verdict"] == "ANTI":
            scored_anti.append((score, 0 if r["source"] == "core" else 1, compact))
        else:
            scored_try.append((score, pref, compact))

    scored_try.sort(key=lambda x: (-x[0], x[1], x[2]["id"]))
    scored_anti.sort(key=lambda x: (-x[0], x[1], x[2]["id"]))
    try_out = [x[2] for x in scored_try[:max_try]]
    anti_out = [x[2] for x in scored_anti[:max_anti]]

    # Guarantee op-level architectural WIN + ANTI recipes surface when the finding belongs to a known hot op
    op_cls = str(finding.get("op_class") or "")
    if not op_cls:
        ev_f = finding.get("evidence") if isinstance(finding.get("evidence"), dict) else {}
        op_cls = classify_kernel_op(str(ev_f.get("short_name") or ev_f.get("kernel") or "")) or ""
    if op_cls in OP_ARCHITECTURAL_RECIPES:
        by_id = {r["id"]: r for r in recipes if _backend_matches(r["backend"], backend)}
        spec = OP_ARCHITECTURAL_RECIPES[op_cls]
        have_try = {r["id"] for r in try_out}
        for rid in spec["win"][:2]:
            if rid not in have_try and rid in by_id:
                r = by_id[rid]
                try_out.append({
                    "id": r["id"], "verdict": r["verdict"], "op": r["op"],
                    "bottleneck": r["bottleneck"], "source": r["source"],
                    "path": r.get("path", ""), "score": 10, "hook": r["hook"][:220],
                })
                have_try.add(rid)
        have_anti = {r["id"] for r in anti_out}
        for rid in spec["anti"][:1]:
            if rid not in have_anti and rid in by_id:
                r = by_id[rid]
                anti_out.append({
                    "id": r["id"], "verdict": r["verdict"], "op": r["op"],
                    "bottleneck": r["bottleneck"], "source": r["source"],
                    "path": r.get("path", ""), "score": 10, "hook": r["hook"][:220],
                })
                have_anti.add(rid)

    return {
        "inferred_ops": sorted(ops),
        "inferred_bottlenecks": sorted(bns),
        "try_recipes": try_out[: max(max_try, 3)],
        "anti_warnings": anti_out[: max(max_anti, 2)],
    }

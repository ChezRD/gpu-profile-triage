"""Deterministic diagnosis-to-KB recipe routing powered by declarative recipe triggers & checklists."""
from __future__ import annotations

import functools
import json
import re
from typing import Any

from .parsing import normalize_kernel_sig
from .recipes_io import _backend_matches, load_recipe_index

# Deterministic signal -> (ANTI trap, WIN replacement) KB pairs surfaced directly by hygiene/audit/ptxas/faial.
SIGNAL_KB_PAIRS: dict[str, dict[str, str]] = {
    "AUDIT_DIVERGENT_LDC": {
        "anti": "unaligned-q8-byte-load-storm-and-byte-perm-bit3-anti",
        "win": "byte-perm-16entry-register-lut-and-packed-3bit-sign-fold",
    },
    "AUDIT_HALF_ZERO_IMMA_K32": {
        "anti": "split-k32-zero-half-mma-anti-and-adjacent-lane-half-load-prefetch",
        "win": "byte-perm-16entry-register-lut-and-packed-3bit-sign-fold",
    },
    "SYNC-08_INLINE_PTX_MISSING_EARLY_CLOBBER": {
        "anti": "inline-ptx-early-clobber-and-pdl-const-restrict-acqbulk-elimination",
        "win": "ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync",
    },
    "SYNC-09_PDL_CONST_RESTRICT_ACQBULK_ELISION": {
        "anti": "inline-ptx-early-clobber-and-pdl-const-restrict-acqbulk-elimination",
        "win": "ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync",
    },
    "SYNC-10_BAR_SYNC_ALIGNED_HAZARD": {
        "anti": "inline-ptx-early-clobber-and-pdl-const-restrict-acqbulk-elimination",
        "win": "cuda-syncthreads-syncwarp-its-and-named-barriers",
    },
    "SYNC-11_NONUNIFORM_SUBGROUP_SHFL_MASK": {
        "anti": "ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap",
        "win": "multivalue-half-split-warp-butterfly-sum",
    },
    "SPILL-01_NOINLINE_OUTPARAM_ACC_ARRAY": {
        "anti": "register-cached-radix-topk-1024t-rf-spill-and-8bank-hist",
        "win": "anti-licm-volatile-lds-and-hash-spill-barrier",
    },
    "SMEM-01_STATIC_AND_EXTERN_SMEM_MISALIGN": {
        "anti": "sts128-fp32-tile-padding-trap-and-xor-swizzle",
        "win": "smem-bank-conflict-cookbook-scan-transpose-64b-and-byte-pack",
    },
    "SYNC-06_RELAXED_SPIN_POLL": {
        "anti": "cuda-graph-node-priority-and-busy-spin-utilization-illusion",
        "win": "ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync",
    },
    "SYNC-06_VOLATILE_FLAG_SPIN": {
        "anti": "cuda-graph-node-priority-and-busy-spin-utilization-illusion",
        "win": "ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync",
    },
    "SYNC-01_INLINE_PTX_NO_VOLATILE_OR_MEM_CLOBBER": {
        "anti": "inline-ptx-early-clobber-and-pdl-const-restrict-acqbulk-elimination",
        "win": "ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync",
    },
    "SYNC-03_ACTIVEMASK_IN_COLLECTIVE": {
        "anti": "ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap",
        "win": "cuda-syncthreads-syncwarp-its-and-named-barriers",
    },
    "SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP": {
        "anti": "ptxas-sm90-cp-async-cache-hint-and-tma-mispredication-traps",
        "win": "ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync",
    },
    "AUDIT_SPILL": {
        "anti": "register-cached-radix-topk-1024t-rf-spill-and-8bank-hist",
        "win": "anti-licm-volatile-lds-and-hash-spill-barrier",
    },
    "PTXAS_SPILL": {
        "anti": "register-cached-radix-topk-1024t-rf-spill-and-8bank-hist",
        "win": "anti-licm-volatile-lds-and-hash-spill-barrier",
    },
    "PTXAS_SHFL_TRAMPOLINE": {
        "anti": "ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap",
        "win": "multivalue-half-split-warp-butterfly-sum",
    },
    "PTXAS_ICACHE_BLOAT": {
        "anti": "ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap",
        "win": "pragma-unroll-sra-mlp-icache-rf-and-smem-rules",
    },
    "AUDIT_SMEM_BYTE_WIDE_ACCESS": {
        "anti": "unaligned-q8-byte-load-storm-and-byte-perm-bit3-anti",
        "win": "smem-bank-conflict-cookbook-scan-transpose-64b-and-byte-pack",
    },
    "AUDIT_SFU_MUFU_OFFLOAD": {
        "anti": "imad-wide-hi-vs-ffma-int-pipe-tradeoff",
        "win": "epilogue-transcendental-lowering",
    },
    "AUDIT_IMAD_WIDE_HI": {
        "anti": "imad-wide-hi-vs-ffma-int-pipe-tradeoff",
        "win": "ozaki2-crt-coprime-moduli-and-fma-magic-mod-reduction",
    },
    "AUDIT_HOST_POLLING_LOOP": {
        "anti": "cuda-host-callback-lazy-worker-affinity-starvation",
        "win": "host-usleep-polling-trap-and-cuda-event-or-mapped-wake",
    },
    "FP_MAT_VIOLATION": {
        "anti": "prescaled-pow2-split-fp16-tc-and-nvfp4-scale-subnormal-cliff",
        "win": "inplace-i32-to-f32-imma-epilogue-and-zero-vram-q8-repack",
    },
    "FAIAL_COST_BC_NONZERO": {
        "anti": "register-cached-radix-topk-1024t-rf-spill-and-8bank-hist",
        "win": "quarter-warp-flipped-sts128-and-stride40-epilogue",
    },
    "FAIAL_COST_UA_UNCOALESCED": {
        "anti": "unaligned-q8-byte-load-storm-and-byte-perm-bit3-anti",
        "win": "linearized-atomicmax-top2-and-preshuffled-imma-lmhead-screen",
    },
    "FAIAL_DRF_RACE": {
        "anti": "cuda-graph-node-priority-and-busy-spin-utilization-illusion",
        "win": "cuda-syncthreads-syncwarp-its-and-named-barriers",
    },
    "UNROLL_HAZARD": {
        "anti": "ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap",
        "win": "pragma-unroll-sra-mlp-icache-rf-and-smem-rules",
    },
}


def surface_kb_pairs_for_signals(
    signals: list[str],
    *,
    max_pairs: int = 4,
    recipes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Map triggered hygiene/audit/ptxas/faial defect signals to deduplicated ANTI+WIN KB pairs."""
    if not signals:
        return []
    db = recipes if recipes is not None else load_recipe_index()
    if not db:
        return []
    by_id = {r["id"]: r for r in db}
    out: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for raw_sig in signals:
        sig = str(raw_sig or "").strip()
        if not sig:
            continue
        spec = SIGNAL_KB_PAIRS.get(sig)
        if spec is None:
            if sig.startswith("FP_MAT_") or sig.startswith("AUDIT_FP_MAT_"):
                spec = SIGNAL_KB_PAIRS.get("FP_MAT_VIOLATION")
            elif sig.startswith("UNROLL-"):
                spec = SIGNAL_KB_PAIRS.get("UNROLL_HAZARD")
            elif "SPILL" in sig or "STACK(" in sig or "REG_CAP" in sig:
                spec = SIGNAL_KB_PAIRS.get("PTXAS_SPILL")
            elif "SHFL_TRAMPOLINE" in sig:
                spec = SIGNAL_KB_PAIRS.get("PTXAS_SHFL_TRAMPOLINE")
            elif "ICACHE" in sig:
                spec = SIGNAL_KB_PAIRS.get("PTXAS_ICACHE_BLOAT")
            elif "SMEM_BANK" in sig or "BC_NONZERO" in sig:
                spec = SIGNAL_KB_PAIRS.get("FAIAL_COST_BC_NONZERO")
            elif "UA_UNCOALESCED" in sig:
                spec = SIGNAL_KB_PAIRS.get("FAIAL_COST_UA_UNCOALESCED")
            elif "DRF_RACE" in sig:
                spec = SIGNAL_KB_PAIRS.get("FAIAL_DRF_RACE")
        if not spec:
            continue
        anti_id = spec.get("anti", "")
        win_id = spec.get("win", "")
        pk = (anti_id, win_id)
        if pk in seen_pairs:
            continue
        anti_r = by_id.get(anti_id) if anti_id else None
        win_r = by_id.get(win_id) if win_id else None
        if not anti_r and not win_r:
            continue
        seen_pairs.add(pk)
        out.append({
            "signal": sig,
            "anti": (
                {"id": anti_r["id"], "verdict": anti_r["verdict"], "hook": anti_r["hook"][:190]}
                if anti_r else None
            ),
            "win": (
                {"id": win_r["id"], "verdict": win_r["verdict"], "hook": win_r["hook"][:190]}
                if win_r else None
            ),
        })
        if len(out) >= max_pairs:
            break
    return out

# Symmetric bottleneck synonym groups (auto-expanded bidirectionally).
_BOTTLENECK_GROUPS: tuple[tuple[str, ...], ...] = (
    ("launch-overhead", "launch-bound"),
    ("register-pressure", "register-spill"),
    ("occupancy", "low-occupancy", "small-grid-underutilization", "small-m-underutilization", "tile-quantization"),
    ("accuracy-parity", "numerics-acceptance"),
    ("measurement", "attribution-gap", "measurement-validity"),
    ("coherence-and-sync", "barrier-bound"),
    ("memory-bandwidth", "repeated-memory-read"),
    ("smem-capacity", "shared-mem-limit"),
    ("memory-capacity", "vram-spill"),
    ("kernel-selection", "dispatch-fallback"),
)

BOTTLENECK_ALIASES: dict[str, set[str]] = {}
for _grp in _BOTTLENECK_GROUPS:
    _s = set(_grp)
    for _tok in _grp:
        BOTTLENECK_ALIASES.setdefault(_tok, set()).update(_s)
BOTTLENECK_ALIASES.setdefault("capture-incompatibility", set()).update({"host-sync", "launch-overhead", "capture-incompatibility"})
BOTTLENECK_ALIASES["tile-quantization"].add("compute-bound")
BOTTLENECK_ALIASES["small-grid-underutilization"].add("scheduling")
BOTTLENECK_ALIASES["small-m-underutilization"].add("scheduling")
BOTTLENECK_ALIASES["smem-capacity"].add("occupancy")
BOTTLENECK_ALIASES["shared-mem-limit"].add("occupancy")

PYTORCH_ONLY_RE = re.compile(
    r"\b(?:torch\.inference_mode|inductor|autocast|torch\.equal|torch\.ops|tvm_ffi|triton|named_parameters|nn\.linear|__dict__|py-spy|asyncio_q|gil-bound)\b",
    re.I,
)
_KW_TOK_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")


@functools.lru_cache(maxsize=512)
def _compile_trigger_re(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)


def expand_bottlenecks(bns: set[str]) -> set[str]:
    expanded: set[str] = set()
    for b in bns:
        bl = b.strip().lower()
        if not bl:
            continue
        expanded.add(bl)
        expanded.update(BOTTLENECK_ALIASES.get(bl, ()))
    return expanded


def _blob_tokens(text: str) -> set[str]:
    toks: set[str] = set()
    for raw in _KW_TOK_RE.findall(text.lower()):
        toks.add(raw)
        if "-" in raw or "_" in raw or "." in raw:
            for part in re.split(r"[-_.]", raw):
                if len(part) >= 2:
                    toks.add(part)
    return toks


def infer_finding_targets(finding: dict[str, Any]) -> tuple[set[str], set[str], set[str]]:
    cat = str(finding.get("category") or "").upper()
    title = str(finding.get("title") or "")
    ev_blob = json.dumps(finding.get("evidence") or {}, ensure_ascii=False)
    blob = f"{cat} {title} {ev_blob}".lower()

    ops: set[str] = set()
    bns: set[str] = set()
    kws: set[str] = set()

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
    elif cat in ("NSYS_BIMODAL_REGIME_DETECTED", "NSYS_CV_GATE_FAILED", "NSYS_BIMODAL_CAPTURE"):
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
    elif cat == "AUDIT_DIVERGENT_LDC":
        ops.update({"gemm.quant", "cuda.kernel"})
        bns.update({"smem-bank-conflict", "compute-bound", "memory-latency"})
        kws.update({"ldc", "lut", "table16", "prmt", "byte_perm", "constant"})
    elif cat == "AUDIT_HALF_ZERO_IMMA_K32":
        ops.update({"gemm.quant", "gemm.projection"})
        bns.add("compute-bound")
        kws.update({"m16n8k32", "m16n8k16", "scale", "imma", "split"})
    elif cat == "AUDIT_DEAD_CODE":
        ops.update({"campaign.method", "kernel.hygiene"})
        bns.update({"measurement", "dispatch-fallback"})
        kws.update({"dead", "revert"})

    if cat != "AUDIT_SFU_MUFU_OFFLOAD" and re.search(
        r"(?:moe|expert|cpu|pcie|weight|kv).{0,20}offload|prefetch|deadline|nvme|\blru\b|engram|ngram|lookup",
        blob,
    ):
        ops.update({"moe.offload", "embedding.lookup", "decode.speculative-draft"})
        bns.update({"memory-capacity", "memory-latency", "scheduling"})
        kws.update({"offload", "prefetch", "deadline", "nvme", "expert", "lookup", "window", "pcie"})

    if re.search(r"bimodal|in_process|telemetry|throttle_status|clocks_event_reasons|power_cap|\bocp\b|l2_flush|cold.?l2|warm.?l2|cache.?control|memory.?sol|sm.?busy|warmup.*bucket|truncat.*log", blob):
        ops.update({"campaign.method", "profiling.methodology"})
        bns.add("measurement")
        kws.update({"bimodal", "telemetry", "ncu", "sol", "l2", "flush", "warmup"})
    # Strict word boundaries prevent `trampoline_spill` from matching `ram.*spill`!
    if re.search(r"\bgtt\b|\bshared_memory\b.{0,20}\bspill\b|\bram\b.{0,20}\bspill\b|\bvram\b.{0,20}\bspill\b|\bubatch\b|\bigpu\b|device_index|root_port|userptr", blob):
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

    if re.search(r"attn|attention|sdpa|flash|kv_cache|kv_store|kv_decode|split_?kv", blob):
        ops.update({"attention.decode", "attention.prefill", "attention.sdpa", "kv-cache", "kv_cache.write"})
        kws.update({"kv", "attention", "sdpa", "split-kv", "softmax"})
    if re.search(r"gemm|gemv|proj|linear|matmul|lm_head|(?<![a-z0-9])head_|ffn|mlp|swiglu|geglu|gate_up|down_proj|w_down|ffn_down|mlp_down|imma|u4s4|s4s4|ternary|trellis|dp4a|bmma|mxfp4|nvfp4", blob):
        ops.update({"gemm.projection", "elementwise.epilogue", "mlp.activation", "cuda.kernel"})
        kws.update({"gemm", "gemv", "epilogue", "lm_head", "argmax"})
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
    if re.search(r"rms_?norm|layer_?norm|qk_?norm|group_?norm|welford|fwht|hadamard|resadd|residual", blob):
        ops.update({"rmsnorm", "rmsnorm+rope", "rmsnorm.residual_fused"})
        kws.update({"norm", "residual", "fwht", "hadamard", "welford", "variance"})
    if re.search(r"\brope\b|rotary", blob):
        ops.update({"rope", "rmsnorm+rope"})
        kws.update({"rope", "rotary"})
    if re.search(r"speculat|draft|(?:spec|tree|draft)[\s_-]+verify|verify_?(?:tokens|tree|draft)|tree_|mtp|suffix|pld|\btau\b|temp=0|looped", blob):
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
    if re.search(r"attn|attention|split_?kv|sdpa|flash_?attn|kv_?[a-z0-9_]*(?:decode|prefill|verify|cache|score|select|gqa|sparse|paged)", s):
        return "attention.verify"
    if re.search(r"\bgdn\b|gdn_|ssm|mamba|conv1d|recur|state_?space|delta_?net|linear_?attn|wy_|kkt_solve", s):
        return "ssm.gdn"
    if re.search(r"(?:^|[\W_])(?:moe|expert|router|routed)(?:$|[\W_])", s):
        return "moe.grouped"
    if re.search(r"gemm|gemv|syrk|trsm|blas|imma|hmma|qmma|bmma|wgmma|tcgen05|omma|ozaki|dp4a|q4_k|q6_k|q8_0|w8a8|w4a8|mxfp4|nvfp4|ffn|mlp|proj|linear|matmul|quant", s):
        return "gemm.quant"
    return None


def _collect_op_checklists(recipes: list[dict[str, Any]], *, backend: str, framework: str) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Build `{op: {'win': [...], 'anti': [...]}}` declaratively from recipe `checklists` metadata."""
    fw = framework.strip().lower()
    raw_ops: dict[str, dict[str, list[tuple[int, dict[str, Any]]]]] = {}
    for r in recipes:
        if not _backend_matches(r["backend"], backend):
            continue
        if fw == "native" and r["source"] != "core":
            if PYTORCH_ONLY_RE.search(f"{r['id']} {r['hook']}".lower()):
                continue
        for chk in (r.get("checklists") or ()):
            op = str(chk.get("op") or "").strip()
            role = str(chk.get("role") or "").strip().lower()
            order = int(chk.get("order") or 0)
            if op and role in ("win", "anti"):
                raw_ops.setdefault(op, {"win": [], "anti": []})[role].append((order, r))
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for op, roles in raw_ops.items():
        out[op] = {
            "win": [r for _, r in sorted(roles["win"], key=lambda x: (x[0], x[1]["id"]))],
            "anti": [r for _, r in sorted(roles["anti"], key=lambda x: (x[0], x[1]["id"]))],
        }
    return out


def build_hot_op_checklists(
    findings: list[dict[str, Any]],
    recipes: list[dict[str, Any]],
    *,
    backend: str = "cuda",
    framework: str = "native",
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Classify top-K hot kernel findings by op and guarantee >=1 WIN + >=1 ANTI KB recipe per hot op."""
    op_map = _collect_op_checklists(recipes, backend=backend, framework=framework)
    kernel_findings = [
        f for f in findings
        if str(f.get("category") or "").startswith(("NSYS_KERNEL", "NCU_"))
    ]
    kernel_findings.sort(key=lambda f: (-float(f.get("impact_ms") or 0.0), str(f.get("id") or "")))

    op_groups: dict[str, dict[str, Any]] = {}
    for f in kernel_findings[: max(1, top_k)]:
        ev = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
        kname = str(ev.get("short_name") or ev.get("kernel") or f.get("title") or "")
        op = classify_kernel_op(kname) or str(f.get("op_class") or "")
        if not op or op not in op_map:
            continue
        grp = op_groups.setdefault(op, {"op": op, "total_impact_ms": 0.0, "kernels": [], "findings": [], "_by_kernel": {}})
        k_dedup = normalize_kernel_sig(kname) or kname.strip() or str(f.get("id") or "")
        imp_f = float(f.get("impact_ms") or 0.0)
        if imp_f > grp["_by_kernel"].get(k_dedup, 0.0):
            grp["_by_kernel"][k_dedup] = imp_f
        grp["total_impact_ms"] = round(sum(grp["_by_kernel"].values()), 3)
        k_disp = kname[:72]
        if k_disp and k_disp not in grp["kernels"]:
            grp["kernels"].append(k_disp)
        fid = str(f.get("id") or "")
        if fid and fid not in grp["findings"]:
            grp["findings"].append(fid)

    checklists: list[dict[str, Any]] = []
    for op, grp in sorted(op_groups.items(), key=lambda kv: (-kv[1]["total_impact_ms"], kv[0])):
        spec = op_map[op]
        win_recs = [{"id": r["id"], "verdict": r["verdict"], "hook": r["hook"][:200]} for r in spec["win"]]
        anti_recs = [{"id": r["id"], "verdict": r["verdict"], "hook": r["hook"][:200]} for r in spec["anti"]]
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


def _declarative_trigger_bonus(recipe: dict[str, Any], cat_u: str, blob: str) -> int:
    best = 0
    for trig in (recipe.get("triggers") or ()):
        req_cats = trig.get("cats") or ()
        if req_cats and not any(cat_u.startswith(c) for c in req_cats):
            continue
        pat = str(trig.get("pattern") or "")
        if pat and _compile_trigger_re(pat).search(blob):
            best = max(best, int(trig.get("weight") or 0))
    return best


_SPECULATIVE_FINDING_RE = re.compile(r"(?:^|[\W_])(?:speculat|draft)", re.I)
_MOE_OFFLOAD_FINDING_RE = re.compile(
    r"(?:^|[\W_])(?:moe|expert|(?<!mufu_)(?<!sfu_)offload|pcie|numa|h2d|d2h|nvme)(?:$|[\W_])",
    re.I,
)


def recommend_for_finding(
    finding: dict[str, Any],
    recipes: list[dict[str, Any]],
    *,
    backend: str = "cuda",
    framework: str = "all",
    max_try: int = 3,
    max_anti: int = 2,
) -> dict[str, Any]:
    ops, bns, kws = infer_finding_targets(finding)
    expanded_bns = expand_bottlenecks(bns)

    cat_u = str(finding.get("category") or "").upper()
    title = str(finding.get("title") or "")
    ev_f = finding.get("evidence") if isinstance(finding.get("evidence"), dict) else {}
    ev_blob = json.dumps(finding.get("evidence") or {}, ensure_ascii=False)
    blob = f"{cat_u} {title} {ev_blob}".lower()
    kname_f = str(ev_f.get("short_name") or ev_f.get("kernel") or title)
    op_cls = (classify_kernel_op(kname_f) or "") or str(finding.get("op_class") or "")
    find_blob_l = f"{title} {kname_f}".lower()
    is_kernel_microarch = cat_u.startswith(("NCU_", "FAIAL_", "HYGIENE_", "PTXAS_")) or bool(op_cls)
    mentions_spec = bool(_SPECULATIVE_FINDING_RE.search(find_blob_l))
    mentions_moe_offload = bool(_MOE_OFFLOAD_FINDING_RE.search(find_blob_l))

    scored_try: list[tuple[int, int, dict[str, Any]]] = []
    scored_anti: list[tuple[int, int, dict[str, Any]]] = []
    fw = framework.strip().lower()

    for r in recipes:
        if not _backend_matches(r["backend"], backend):
            continue
        r_blob = f"{r['id']} {r['hook']}".lower()
        if fw == "native" and r["source"] != "core" and PYTORCH_ONLY_RE.search(r_blob):
            continue
        r_op = r["op"].lower()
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
        aff_pts = _declarative_trigger_bonus(r, cat_u, blob)
        if score == 0 and aff_pts == 0:
            continue
        score += aff_pts
        r_toks = _blob_tokens(r_blob)
        kw_hits = sum(
            1 for kw in kws
            if (kw in r_toks) or (len(kw) >= 6 and kw in r_blob)
        )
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
    if max_try >= 3 and len(bns) >= 2 and len(scored_try) > max_try:
        try_out: list[dict[str, Any]] = []
        bn_counts: dict[str, int] = {}
        overflow: list[tuple[int, dict[str, Any]]] = []
        top_score = scored_try[0][0]
        for sc, _pr, item in scored_try:
            bn_k = str(item.get("bottleneck") or "").lower()
            # Keep diversity across bottlenecks without demoting strong trigger matches (>2 pts ahead)
            if bn_counts.get(bn_k, 0) < 2 or sc >= top_score - 1:
                try_out.append(item)
                bn_counts[bn_k] = bn_counts.get(bn_k, 0) + 1
                if len(try_out) >= max_try:
                    break
            else:
                overflow.append((sc, item))
        if len(try_out) < max_try:
            try_out.extend(it for _, it in overflow[: max_try - len(try_out)])
    else:
        try_out = [x[2] for x in scored_try[:max_try]]
    anti_out = [x[2] for x in scored_anti[:max_anti]]

    op_map = _collect_op_checklists(recipes, backend=backend, framework=fw)
    if op_cls in op_map:
        spec = op_map[op_cls]
        have_try = {r["id"] for r in try_out}
        for r in spec["win"][:2]:
            if len(try_out) >= max_try:
                break
            if r["id"] not in have_try:
                try_out.append({
                    "id": r["id"], "verdict": r["verdict"], "op": r["op"],
                    "bottleneck": r["bottleneck"], "source": r["source"],
                    "path": r.get("path", ""), "score": 10, "hook": r["hook"][:220],
                })
                have_try.add(r["id"])
        have_anti = {r["id"] for r in anti_out}
        for r in spec["anti"][:1]:
            if len(anti_out) >= max_anti:
                break
            if r["id"] not in have_anti:
                anti_out.append({
                    "id": r["id"], "verdict": r["verdict"], "op": r["op"],
                    "bottleneck": r["bottleneck"], "source": r["source"],
                    "path": r.get("path", ""), "score": 10, "hook": r["hook"][:220],
                })
                have_anti.add(r["id"])

    return {
        "inferred_ops": sorted(ops),
        "inferred_bottlenecks": sorted(bns),
        "try_recipes": try_out[:max(0, max_try)],
        "anti_warnings": anti_out[:max(0, max_anti)],
    }

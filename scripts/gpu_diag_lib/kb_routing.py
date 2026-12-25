"""Deterministic diagnosis-to-KB recipe routing and canonical bottleneck matching."""
from __future__ import annotations

import json
import re
from typing import Any

# Bidirectional canonical bottleneck synonyms matching references/recipes-index.md
BOTTLENECK_ALIASES: dict[str, set[str]] = {
    "launch-bound": {"launch-overhead", "launch-bound"},
    "launch-overhead": {"launch-overhead", "launch-bound"},
    "register-spill": {"register-pressure", "register-spill"},
    "register-pressure": {"register-pressure", "register-spill"},
    "low-occupancy": {"occupancy", "low-occupancy"},
    "small-grid-underutilization": {"occupancy", "scheduling", "small-grid-underutilization"},
    "small-m-underutilization": {"occupancy", "scheduling", "small-m-underutilization"},
    "tile-quantization": {"occupancy", "compute-bound", "tile-quantization"},
    "occupancy": {"occupancy", "low-occupancy", "small-grid-underutilization", "tile-quantization"},
    "numerics-acceptance": {"accuracy-parity", "numerics-acceptance"},
    "accuracy-parity": {"accuracy-parity", "numerics-acceptance"},
    "attribution-gap": {"measurement", "attribution-gap"},
    "measurement-validity": {"measurement", "measurement-validity"},
    "measurement": {"measurement", "attribution-gap", "measurement-validity"},
    "barrier-bound": {"coherence-and-sync", "barrier-bound"},
    "coherence-and-sync": {"coherence-and-sync", "barrier-bound"},
    "repeated-memory-read": {"memory-bandwidth", "repeated-memory-read"},
    "capture-incompatibility": {"host-sync", "launch-overhead", "capture-incompatibility"},
    "smem-capacity": {"smem-capacity", "shared-mem-limit", "occupancy"},
    "shared-mem-limit": {"smem-capacity", "shared-mem-limit", "occupancy"},
    "memory-capacity": {"memory-capacity", "vram-spill"},
    "vram-spill": {"memory-capacity", "vram-spill"},
    "kernel-selection": {"kernel-selection", "dispatch-fallback"},
    "dispatch-fallback": {"kernel-selection", "dispatch-fallback"},
}

PYTORCH_ONLY_RE = re.compile(
    r"\b(?:torch\.inference_mode|inductor|autocast|torch\.equal|torch\.ops|tvm_ffi|triton|named_parameters|nn\.linear|__dict__|py-spy|asyncio_q|gil-bound)\b",
    re.I,
)

# Surgical high-precision recipe affinity boosts for recurring GPU bottlenecks
# Each rule: (compiled_regex_on_blob, optional_required_cat_prefixes, {recipe_id: bonus})
_AFFINITY_RULES: list[tuple[re.Pattern[str], tuple[str, ...], dict[str, int]]] = [
    (
        re.compile(r"kv_gqa_multi_read"),
        (),
        {
            "multiquery-imma-single-kv-read": 12,
            "bmma-1bit-coarse-kv-prefilter": 5,
            "split-kv-makespan-heuristic-and-warp-parallel-merge": 4,
        },
    ),
    (
        re.compile(r"stage2_splitkv_merge_underfilled"),
        (),
        {
            "split-kv-makespan-heuristic-and-warp-parallel-merge": 12,
            "adaptive-split-k-kv-only-when-sm-starved": 5,
        },
    ),
    (
        re.compile(r"audit_host_polling_loop|\busleep\b|sleep_for|nanosleep|sched_yield"),
        (),
        {
            "host-usleep-polling-trap-and-cuda-event-or-mapped-wake": 8,
            "cuda-graph-conditional-while-autonomy": 5,
            "persistent-gpu-task-ring-buffer": 3,
        },
    ),
    (
        re.compile(r"smem_bank_conflicts|bank_conflict|uncoalescedsharedaccess|shared_excessive|sts\.128|ldsm"),
        (),
        {
            "cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook": 6,
            "ldsm-x4-sts128-swizzle-phase-and-cp-async-zerofill": 5,
            "ldgsts-128b-excessive-wavefronts-and-row-width-split": 4,
            "smem-bank-conflict-cookbook-scan-transpose-64b-and-byte-pack": 4,
            "smem-xor-swizzle-faial-bc-and-cost-proof": 4,
            "sts128-fp32-tile-padding-trap-and-xor-swizzle": 4,
        },
    ),
    (
        re.compile(r"(?:ldgsts|cp\.async).*?(?:uncoalescedshared|shared_excessive|sh_exc|8\.0w|7\.0w|bank|conflict)|(?:uncoalescedshared|shared_excessive|sh_exc).*?(?:ldgsts|cp\.async|64\s*b/row)"),
        (),
        {
            "ldgsts-128b-excessive-wavefronts-and-row-width-split": 10,
            "cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook": 5,
            "ldsm-x4-sts128-swizzle-phase-and-cp-async-zerofill": 4,
        },
    ),
    (
        re.compile(r"swizzle<\s*\d|swizzle_bms|swizzle_128b|swizzle_64b|swizzle_32b|stmatrix|(?:ldmatrix|ldsm|sm_out).*?(?:swizzle|bank|conflict)"),
        (),
        {
            "cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook": 9,
            "ldsm-x4-sts128-swizzle-phase-and-cp-async-zerofill": 6,
        },
    ),
    (
        re.compile(r"audit_smem_byte_wide_access|lds\.s8|lds\.u8|sts\.u8|conflict_free_offset|blelloch|prefix.?sum|lds\.64|sts\.64|(?:transpose|scan|reduce).*?(?:bank|conflict|smem|pad|xor)"),
        (),
        {
            "smem-bank-conflict-cookbook-scan-transpose-64b-and-byte-pack": 10,
            "cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook": 4,
        },
    ),
    (
        re.compile(r"batch_t|barrier_exempt|start_tile|usched_info|\bopex\b|yield\s*=\s*1|control.?code.*(?:sass|yield|barrier)"),
        (),
        {
            "sass-control-codes-batch-t-barrier-exempt-and-yield-cost": 10,
            "sass-lsu-shfl-vs-lds-and-rf-parity-rules": 4,
        },
    ),
    (
        re.compile(r"\buffma\b|\bufadd\b|\bufmul\b|\buf2fp\b|r\[ur|256\s*uniform|uniform.?fp|udp.?forwarding|(?:sm_?120|blackwell).*?(?:uniform.?reg|ur255|indexed.?gpr)"),
        (),
        {
            "sm120-256-uniform-regs-indexed-gpr-and-uniform-fp": 10,
            "sm100-credux-f32-and-cross-arch-opcode-recycling": 4,
        },
    ),
    (
        re.compile(r"\bcredux\b|redux\.sync\.(?:min|max)\.f32|redux\.f32|\bclmad\b|0x2cc|0x236|0x235|0x3d2|opcode.?recycl|ldcu\.64"),
        (),
        {
            "sm100-credux-f32-and-cross-arch-opcode-recycling": 10,
            "sm120-256-uniform-regs-indexed-gpr-and-uniform-fp": 4,
        },
    ),
    (
        re.compile(r"\bftz\b|subnormal|denormal|div\.rn\.f32|div\.approx\.ftz|sqrt\.rn\.f32|use_fast_math|noftz|__fdividef"),
        (),
        {
            "ftz-subnormal-div-sqrt-speedup-vs-underflow-trap": 10,
            "epilogue-transcendental-lowering": 5,
            "magic-rcp-and-rsqrt-fma-nr-sfu-offload": 4,
        },
    ),
    (
        re.compile(r"\btex2d\b|\btld4\b|\btmu\b|\bttu\b|rt.?core|bvh|9.?bit.*interp|1\.8.*fixed|tex2dgather|tex1dfetch"),
        (),
        {
            "texture-tmu-and-rt-core-ttu-offload-boundaries": 10,
            "fixed-function-gpu-offload-de-nvenc-ofa-tma-and-rops": 4,
        },
    ),
    (
        re.compile(r"decompression.?engine|cumembatchdecompressasync|nvcomp|\bnvenc\b|me.?only|\bnvofa\b|optical.?flow|green.?context|cugreenctxcreate|cp\.reduce\.async\.bulk|\brop\b.*blend|rasterizer.*offload"),
        (),
        {
            "fixed-function-gpu-offload-de-nvenc-ofa-tma-and-rops": 10,
            "texture-tmu-and-rt-core-ttu-offload-boundaries": 4,
        },
    ),
    (
        re.compile(r"imma\.sp|hmma\.sp|qmma\.sp|omma\.sf\.sp|mma\.sp|2:4\s*spars|f2fp\.satfinite\.e4m3|f2fp\.f16\.e4m3|hmnmx2|hsetp2|hfma2\.bf16|cvt\.rs.*e2m1|ldg\.e\.enl2\.256|\bstsm\b"),
        (),
        {
            "sparse-2to4-tc-fp8-kv-convert-and-bf16x2-simd-sm89-sm120": 12,
            "consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma": 4,
            "blackwell-sm120-omma-e0m3-and-qmma-e3m4-uniform-int4-replacement": 3,
        },
    ),
    (
        re.compile(r"redux\.sum|__reduce_add_sync|bar\.red|b2r\.result|__syncthreads_count|bar\.arv|bar\.arrive|match\.all|__match_all_sync|atoms\.popc\.inc"),
        (),
        {
            "redux-sum-bar-red-split-bar-arv-and-vote-match-collectives": 12,
            "consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma": 4,
            "moe-warp-match-aggregated-routing-atomics": 4,
        },
    ),
    (
        re.compile(r"\bupopc\b|\buflo\b|\bubrev\b|\bvoteu\b|\bsgxt\b|lea\.hi\.sx32|prmt\.rc16|prmt\.ecl|mufu\.rcp64h|mufu\.rsq64h|mufu\.sqrt|cs2r.*sr_clock|s2ur.*sr_clock"),
        (),
        {
            "udp-upopc-uflo-mufu-avoidance-sgxt-lea-prmt-and-fp64-seed-sfu": 12,
            "unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality": 5,
        },
    ),
    (
        re.compile(r"cctl\.e\.rml2|discard\.global\.l2|cctl\.e\.pf[12]|prefetch\.global\.l2|red\.e\.add|redg\.e\.add|atomg\.e\.add|ldg\.e\.lu|\bsuld\b|\bsust\b|surf2d|invocation_reorder|reorderthread"),
        (),
        {
            "l2-discard-cctl-rml2-fire-and-forget-red-prefetch-and-evict-hints": 12,
            "ldg-ef-streaming-only-forbid-batched-imma": 4,
            "l2-persisting-access-window-hitratio-and-ctx-reset": 3,
        },
    ),
    (
        re.compile(r"idp\.2a|__dp2a|__vminu4|__vmaxs4|__vadd4|__vavgu4|bfe\.s32|\bbmsk\b|prmt\.f4e|prmt\.rc8|tex1dfetch.*char4|tld\.scr|hfma2.*imma|dfma.*imma|(?:popc|clz|flo\.u32|brev).*(?:mufu|ex2|xu|imma)|uldc.*ldc"),
        (),
        {
            "unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality": 12,
            "consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma": 5,
            "sub5bit-trellis-kv-alt-pipe-unpack-vabsdiff4-prmt-redux-lut": 4,
        },
    ),
    (
        re.compile(r"bit.?plane.*bmma|bmma.*(?:p\s*\*\s*q|crossover|imma\.s4|168256)|asyncenginecount|dual.*copy.?engine|(?:h2d|d2h|d2d).*(?:overlap|concurrent).*(?:imma|gemm|bw)"),
        (),
        {
            "bmma-bitplane-pq-crossover-and-dual-ce-dma-overlap": 12,
            "fixed-function-gpu-offload-de-nvenc-ofa-tma-and-rops": 4,
            "pageable-staging-and-p2p-write-probe": 3,
        },
    ),
    (
        re.compile(r"(?:imma|bmma|hmma).*?(?:co.?issue|shfl|mufu|lsu|cliff|pipe.?budget|5.?pipe)|(?:shfl|lsu).*?(?:2\.0|cliff|imma|bmma|hmma)|16\.0\s*cyc/mma"),
        (),
        {
            "consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma": 10,
            "sass-lsu-shfl-vs-lds-and-rf-parity-rules": 5,
        },
    ),
    (
        re.compile(r"vabsdiff4|__vabsdiffu4|trellis.*(?:error|viterbi|lut|unpack)|(?:sub.?5.?bit|codebook|pair.?lut|kv.?quant).*?(?:unpack|prmt|0x4b000000|redux|dp4a|swar)|cvt\.rn\.f16x2\.e2m1x2|ldsm\.16\.mt88"),
        (),
        {
            "sub5bit-trellis-kv-alt-pipe-unpack-vabsdiff4-prmt-redux-lut": 10,
            "consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma": 5,
            "swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant": 4,
        },
    ),
    (
        re.compile(r"(?:sm_ds|wy_apply|wy_factor|float\s*\[|\bpad\b|sts\.128).*?(?:bank|conflict|uncoalescedshared|smem)|(?:bank|conflict|uncoalescedshared).*?(?:sm_ds|wy_apply|wy_factor|sts\.128)"),
        (),
        {
            "sts128-fp32-tile-padding-trap-and-xor-swizzle": 7,
            "ldsm-x4-sts128-swizzle-phase-and-cp-async-zerofill": 5,
        },
    ),
    (
        re.compile(r"audit_fp_mat_smem_float_tile"),
        (),
        {
            "gdn-wy-fp32-smem-boundary-and-tri-alias": 6,
            "ozaki3-and-split-fp16-for-high-dynamic-range-recurrence": 5,
            "sts128-fp32-tile-padding-trap-and-xor-swizzle": 4,
        },
    ),
    (
        re.compile(r"(?:gdn|wy_factor|wy_apply|pk_dn_|split_dv|kkt_solve|chunk_prepare)"),
        (),
        {
            "gdn-wy-m16-smem-cliff-and-split-dv-waves": 4,
            "gdn-wy-fp32-smem-boundary-and-tri-alias": 3,
            "gdn-algebraic-gate-factoring-and-decay-truncation": 3,
            "ozaki3-and-split-fp16-for-high-dynamic-range-recurrence": 3,
        },
    ),
    (
        re.compile(r"(?:gdn|wy|split_dv|pk_dn_).*?(?:sm_starved|occupancy|waves|barrier)|(?:sm_starved|occupancy|waves|barrier).*?(?:gdn|wy|split_dv|pk_dn_)"),
        (),
        {
            "gdn-wy-m16-smem-cliff-and-split-dv-waves": 7,
        },
    ),
    (
        re.compile(r"(?:gdn|conv1d|recur).*?(?:rollback|replay|fold|turn|parity)|(?:rollback|replay|fold).*?(?:gdn|conv1d|state)"),
        (),
        {
            "gdn-deferred-replay-conv-ring-and-bank-parity": 6,
            "non-mutating-deferred-state-rollback": 5,
        },
    ),
    (
        re.compile(r"(?:prefill|flash_attn|flashattn|sdpa).*?(?:attn|flash|sdpa|64k|softmax|sfu|mufu|compute)|(?:attn|flash).*?prefill"),
        (),
        {
            "attn-prefill-64k-compute-and-sfu-roofline": 6,
            "lazy-binade-softmax-rebase-skips-acc-rescale": 5,
            "gqa-head-in-m-tile-and-tc-rowsum-prefill": 4,
            "int8-softmax-fixed-p127-underflow-collapse": 5,
        },
    ),
    (
        re.compile(r"(?:attn|k5v5|split_kv|splitkv|part_ml|merge_sink).*?(?:sm_starved|partial_wave|sparse_global_st|uncoalesced_global|waves|occupancy)|(?:sparse_global_st|uncoalesced_global|sm_starved).*?(?:attn|k5v5|part_ml|split_kv)"),
        (),
        {
            "split-kv-makespan-heuristic-and-warp-parallel-merge": 7,
            "adaptive-split-k-kv-only-when-sm-starved": 4,
        },
    ),
    (
        re.compile(r"(?:kv|k5v5|fp4|nvfp4|int4).*?(?:hadamard|fwht|rotat|mean|quant|softmax|pshift|p127)|(?:hadamard|fwht).*?kv"),
        (),
        {
            "kv-hadamard-rotation-requires-k-mean-removal-first": 6,
            "kv-collinearity-gate-for-dual-regime-rotation": 4,
            "underflow-aware-p-exponent-shift-for-lowbit-pv": 4,
            "dual-residual-query-stacked-mma-for-4bit-attn": 3,
        },
    ),
    (
        re.compile(r"(?:moe|expert|group_coalesce|lru_plan|route|hist).*?(?:atom|atomicmin|atomicadd|atomicexch|coheren|barrier)|(?:atom|atomicmin|atomicadd|atomicexch).*?(?:moe|expert|coalesce|lru|route)"),
        (),
        {
            "moe-warp-match-aggregated-routing-atomics": 8,
        },
    ),
    (
        re.compile(r"(?:moe|expert|offload|lru).*?(?:pcie|h2d|d2h|memcpy|idle|vram|capacity|mtp|prefetch)|(?:nsys_pcie_memcpy|nsys_gpu_idle).*?(?:moe|expert|offload)"),
        (),
        {
            "moe-pcie-vs-cpu-reuse-threshold-and-kv-pin-clash": 6,
            "moe-offload-mtp-union-and-layer-cache-allocation": 6,
        },
    ),
    (
        re.compile(r"(?:trit_verify|ternary|ptq1|5-?trit).*?(?:sm_starved|waves|grid|occupancy)|(?:sm_starved|waves).*?(?:trit_verify|gemm|imma|u4s4|q4k)"),
        (),
        {
            "sub-4bit-sm-starved-tile-and-splitk-balance": 6,
        },
    ),
    (
        re.compile(r"(?:trit|ternary|ptq1|5-?trit|bmma).*?(?:mio|compute|unpack|lut|div|imma|dp4a)"),
        (),
        {
            "ternary-5trit-base3-mul-and-unsigned-dp4a-gsum": 6,
            "smem-lut-variable-bitstream-and-bmma-pq-ge8-anti": 6,
        },
    ),
    (
        re.compile(r"(?:e2m1|mxfp4|nvfp4|lloyd|codebook|prmt).*?(?:imma|dp4a|dequant|mio|fp8|e4m3)"),
        (),
        {
            "prmt-register-codebook-34bit-and-e2m1-to-imma": 6,
            "bit-placement-e2m1-to-e4m3-fp8-tc-decode": 4,
        },
    ),
    (
        re.compile(r"(?:imma|dp4a|gemm|trit_verify).*?(?:i2f|f2i|epilogue|sfu_or_epilogue|short_scoreboard|imad\.wide|imad\.hi|mufu)|(?:sfu_or_epilogue|short_scoreboard|mio_throttled)"),
        (),
        {
            "int8-imma-magic-bias-fp32-epilogue": 4,
            "sass-lsu-shfl-vs-lds-and-rf-parity-rules": 5,
            "imad-wide-hi-vs-ffma-int-pipe-tradeoff": 4,
        },
    ),
    (
        re.compile(r"(?:fwht|hadamard).*?(?:mio|shfl|smem|rmsnorm|64k)"),
        (),
        {
            "tensor-core-h16-fwht-and-64k-register-split": 6,
            "rmsnorm-fwht-quant-one-pass-smem": 4,
        },
    ),
    (
        re.compile(r"(?:pascal|sm_61|sm_70|mmvq|q8_1|planar).*?(?:dp4a|gemv|coalesc|uncoalesced|latency)"),
        (),
        {
            "planar-transposed-q8-act-and-sm61-cg-bypass": 7,
        },
    ),
    (
        re.compile(r"shfl_trampoline_spill|ret\.rel\.nodec|call\.rel\.noinc|(?:warpsync|shfl).*(?:trampolin|outlin|ldl\.lu|stl\s*\[r1)|outlined_call.*(?:shfl|warpsync|stl|ldl)"),
        (),
        {
            "ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap": 12,
            "zero-stack-local-spill-ban": 4,
            "consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma": 3,
        },
    ),
    (
        re.compile(r"audit_spill|spill_bound|local_mem_spill"),
        (),
        {
            "zero-stack-local-spill-ban": 6,
            "large-acc-4stage-reg-spill-and-consumer-hmma-f16-acc": 5,
        },
    ),
    (
        re.compile(r"megakernel|\bgsync\b|cooperative_groups|grid_group|cctl\.ivall"),
        (),
        {
            "megakernel-grid-barrier-cctl-ivall-vs-cuda-graph-conditionals": 7,
            "cuda-graph-conditional-while-autonomy": 4,
        },
    ),
    (
        re.compile(r"birkhoff|sinkhorn|\bmhc\b|hc_pre|hc_post|hc_r3"),
        (),
        {
            "mhc-birkhoff-3d-dual-newton-warp-registers": 7,
            "hc-pre-rmsnorm-mul-register-fusion": 6,
        },
    ),
    (
        re.compile(r"(?:spec|draft|dflash|dspine|dmtp|soft_?mtp|tree_|mtp|k4v|suffix|hidraft|opq).*?(?:cliff|m=24|tile|verify|vocab|kv|accept|quant|launch|bridge|anchor|catchup|commit|lattice|tree)"),
        (),
        {
            "dmtp-cooperative-mtp-anchor-feeding-and-stream-overlap": 6,
            "dspine-adjacent-causal-injection-block-drafting": 5,
            "three-way-hybrid-speculative-tree-mtp-diffusion-suffix": 5,
            "batched-mtp-step2-tree-and-soft-mtp-kl-distillation": 4,
            "speculative-tree-tile-cliff-and-marginal-survival-stop": 5,
            "speculative-block-diffusion-kv-conditioning": 4,
            "speculative-hierarchical-drafter-kv-overlapped-fetch": 4,
            "speculative-draft-quant-outlier-kl-and-preverify": 4,
            "spectree-cost-fit-and-draft-vocab-ceiling": 4,
        },
    ),
    (
        re.compile(r"engram|ngram|lookup_table|conditional_memory|prefetch_deadline|\bnvme\b"),
        (),
        {
            "lookup-table-placement-by-prefetch-deadline": 7,
            "lookup-table-row-norm-quantization-over-ls": 5,
        },
    ),
    (
        re.compile(r"(?:looped|loop_?spec|loop_?cache|loop_?max|wavefront).*?(?:kv|loop|outer_gemv)|outer_gemv|ldg\.e\.u16|i2fp\.f32"),
        (),
        {
            "looped-transformer-cyclic-kv-and-shallow-decouple": 6,
            "looped-kv-scalar-u16-load-and-kloop-i2fp-anti": 7,
        },
    ),
    # --- Verified micro-arch & systems playbook routing rules ---
    (
        re.compile(r"(?:sfu_or_epilogue|mufu\.ex2|softmax|exp2).*?(?:exp2|softmax|mufu|sfu|f2i|cody|prefill)"),
        (),
        {
            "cody-waite-fma-exp2-offload-zero-f2i": 7,
            "lazy-binade-softmax-rebase-skips-acc-rescale": 4,
        },
    ),
    (
        re.compile(r"qmma|f16\.e4m3|fp8.*accum|sm_?89.*fp8"),
        (),
        {
            "sm89-qmma-f16-acc-2x-ceiling-and-fp32-promotion": 7,
            "fp8-wgmma-fast-accum-drift-and-two-level-fp32-promotion": 5,
        },
    ),
    (
        re.compile(r"fast_accum|two.?level.*fp32|wgmma.*fp8"),
        (),
        {
            "fp8-wgmma-fast-accum-drift-and-two-level-fp32-promotion": 8,
        },
    ),
    (
        re.compile(r"nvfp4|mxfp4|ue8m0|ue4m3|block_scale"),
        (),
        {
            "nvfp4-vs-mxfp4-scale-encoding-and-layout-cliff": 7,
        },
    ),
    (
        re.compile(r"tcgen05|\btmem\b|wgmma|cta_group|sm_?100|sm_?120"),
        (),
        {
            "sm89-sm90-sm100-sm120-cross-rung-execution-cliffs": 8,
        },
    ),
    (
        re.compile(r"\bclc\b|clusterlaunchcontrol|mbarrier|expect_tx|fence_view_async"),
        (),
        {
            "clc-work-stealing-and-mbarrier-race-traps": 8,
        },
    ),
    (
        re.compile(r"\bpdl\b|\bgdc\b|griddepcontrol|launch_dependents|acqbulk|preexit|programmatic.*launch"),
        (),
        {
            "pdl-gdc-prologue-overlap-vs-sm-saturation-cliff": 8,
        },
    ),
    (
        re.compile(r"multimem|\bnvls\b|ld\.global\.cv|ipc.*epoch|epoch.*ipc"),
        (),
        {
            "multimem-nvls-and-ipc-cv-graph-epoch-coherence": 8,
        },
    ),
    (
        re.compile(r"stg\.e\.u16|stg\.u16|slice.*align|scalar_store"),
        (),
        {
            "dynamic-slice-alignment-elision-and-store-scalarization-anti": 8,
        },
    ),
    (
        re.compile(r"\btma\b|cp\.async\.bulk|zfill|oob.*padding"),
        (),
        {
            "tma-emulation-oob-zero-fill-and-store-overhead": 7,
        },
    ),
    (
        re.compile(r"coarsen|cp\.async\.cg|ldgsts\.e\.bypass"),
        (),
        {
            "orthogonal-thread-coarsening-and-cp-async-l1-bypass": 7,
        },
    ),
    (
        re.compile(r"stream.?0|default.?stream|implicit.?sync|streamcaptureimplicit|nonblocking|multi.?stream"),
        (),
        {
            "default-stream-implicit-sync-serializes-side-streams": 8,
        },
    ),
    (
        re.compile(r"bucket.*overshoot|overshoot.*bucket|pad.*graph|graph.*pad|padding.*bucket"),
        (),
        {
            "cuda-graph-padding-bucket-overshoot": 8,
        },
    ),
    (
        re.compile(r"sanitize|racecheck|initcheck|synccheck|memcheck|invalid memcpy_async|divergent.*barrier|uninitialized.*shared"),
        (),
        {
            "compute-sanitizer-cp-async-and-divergent-sync-hazards": 8,
            "smem-xor-swizzle-faial-bc-and-cost-proof": 4,
        },
    ),
    (
        re.compile(r"memory.?sol|cache.?control|sol%|l1tex.*dram|dram.*2%"),
        (),
        {
            "ncu-sol-and-stall-ratio-misattribution": 8,
        },
    ),
    (
        re.compile(r"sm__throughput.*(?:low|tensor|flop)|sm.?busy|at.?roof|absmax.*pad|all.?ones"),
        (),
        {
            "ncu-sm-busy-vs-flop-roofline-and-whitebox-all-ones-trap": 8,
            "ceiling-estimates-expire-when-the-tip-moves": 5,
        },
    ),
    (
        re.compile(r"memset|fillfunctor|zero.?fill|cudamalloc|cudafree|cudaeventcreate"),
        (),
        {
            "unneeded-zero-fill-and-allocator-churn-on-hot-path": 7,
        },
    ),
    (
        re.compile(r"no_instruction|icache|if constexpr|runtime.?bool"),
        (),
        {
            "runtime-bool-guard-vs-constexpr-icache-bloat": 7,
        },
    ),
    (
        re.compile(r"cudadevicegetattribute|getdeviceproperties|queue.?depth|early.?exit"),
        (),
        {
            "implicit-d2h-sync-and-driver-query-queue-starvation": 8,
        },
    ),
    (
        re.compile(r"warmup.*bucket|bucket.*hole|jit.*stall|truncat.*log|ignore.?eos"),
        (),
        {
            "warmup-bucket-holes-and-truncated-log-bias": 8,
        },
    ),
    (
        re.compile(r"l2_flush|cold.?l2|warm.?l2|memset.*flush|dirty.*writeback"),
        (),
        {
            "cold-l2-read-flush-vs-warm-cache-and-memset-writeback-illusion": 8,
            "single-launch-bytes-set-the-bandwidth-roofline": 5,
        },
    ),
    (
        re.compile(r"accesspolicywindow|persistingl2|l2.*(?:persist|thrash|hitratio|set.?aside)"),
        (),
        {
            "l2-persisting-access-window-hitratio-and-ctx-reset": 8,
        },
    ),
    (
        re.compile(r"(?:layernorm|layer_norm|welford|variance).*?(?:parity|cancel|accuracy|mufu|sfu|shfl|2pass|eps|shifted)|e\[x\^2\]"),
        (),
        {
            "welford-vs-two-pass-centered-and-naive-variance-norm": 8,
        },
    ),
    (
        re.compile(r"cp\.async.*stage|stages.*4|launch__occupancy_limit_shared_mem|maxdynamicsharedmemory|48.?k"),
        (),
        {
            "cp-async-stage-depth-vs-48kb-optin-and-smem-occupancy-cliff": 8,
            "large-acc-4stage-reg-spill-and-consumer-hmma-f16-acc": 4,
        },
    ),
    (
        re.compile(r"(?:persistent.*(?:cta|gemm|tile)|group_m|tile.*swizzle).*?(?:ada|sm_?89|reg|occupancy|regress)"),
        (),
        {
            "persistent-cta-loop-and-group-m-register-cliff-on-ada": 8,
        },
    ),
    (
        re.compile(r"misaligned|float4.*stride|uint4.*stride|sub.?warp.*mask|0xffffffff.*shfl|negative.*max"),
        (),
        {
            "vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap": 8,
        },
    ),
    (
        re.compile(r"swapab|(?:small.?m|m\s*<=?\s*16|tile_quantization_suspect).*?(?:gemm|proj|mma|imma|hmma)"),
        (),
        {
            "swapab-small-m-tensor-core-mapping": 7,
        },
    ),
    (
        re.compile(r"iq1|iq2|iq3|nonuniform.*pack|dequant.*f16|fp16_fallback|missing_kernel"),
        (),
        {
            "nonuniform-iq2-iq3-pack-kernel-coverage-cliff": 8,
        },
    ),
    (
        re.compile(r"(?:kl|2k|2048|short24|short_prompt).*?(?:q8|dp4a|decode|gdn|recurrent)|(?:q8|dp4a).*?(?:2k|2048|short).*?kl"),
        (),
        {
            "broad-q8-dp4a-decode-short-prompt-kl-trap": 8,
        },
    ),
    (
        re.compile(r"fp22|\bqsa\b|sparse_attn|radix.*topk"),
        (),
        {
            "sparse-attention-tc-indexer-radix-topk-and-fp22-split-prefill": 8,
        },
    ),
    (
        re.compile(r"(?:prefill|cosine|greedy).*?(?:accept|spec|draft|continuation)|sha256.*verify"),
        (),
        {
            "prefill-kernel-parity-shifts-speculative-acceptance": 8,
        },
    ),
    (
        re.compile(r"bimodal|in_process|telemetry.*alias|throttle_status|clocks_event_reasons|power_cap|\bocp\b"),
        (),
        {
            "bimodal-process-latching-and-telemetry-aliasing": 8,
        },
    ),
    (
        re.compile(r"\bgtt\b|shared_memory.*spill|ram.*spill|vram.*spill|igpu|device_index|root_port|mmap.*hang|userptr"),
        (),
        {
            "pci-topology-device-index-skew-and-silent-ram-spill": 8,
        },
    ),
    (
        re.compile(r"\bubatch\b|microbatch.*moe|moe.*ubatch"),
        (),
        {
            "ubatch-size-moe-nonmonotonic-prefill-cliff": 8,
        },
    ),
    (
        re.compile(r"(?:eagle|tau|temp=0|nspec|sampling).*?(?:spec|draft|accept|regress|ceiling)|(?:spec|draft).*?(?:tau|temp=0|sampling)"),
        (),
        {
            "speculative-small-model-tau-ceiling-and-sampling-bias": 8,
        },
    ),
    (
        re.compile(r"affine.*factor|factor.*bias|precise::divide|cancellation.*q4"),
        (),
        {
            "affine-q4-group-factoring-cancellation-and-f32-divide-provenance": 8,
        },
    ),
    (
        re.compile(r"rotating.*kv|left_pad.*kv|n_kv_max|(?:131072|8192|long.?offset).*rope"),
        (),
        {
            "rotating-kv-mask-physical-slot-desync-and-long-offset-rope": 8,
        },
    ),
    # --- Hardware LDSM unpack, int16 IMAD kScaleK, MXFP4 PRMT, Blackwell E0M3/E3M4, SWAR/REDUX, MoE EF/Split-K ---
    (
        re.compile(r"ldsm.*(?:s4|s2|0x83b|unpack|dequant)|w4a8.*ldsm|w2a4|ldmatrix\.sync\.aligned\.m8n16|nvdisasm.*0x83b"),
        (),
        {
            "hw-ldsm-s4-to-s8-and-s2-to-s4-unpack-and-disasm-trap": 9,
            "imma-16832-s8-and-s4-consumer-ceilings": 4,
        },
    ),
    (
        re.compile(r"kscalek\s*=\s*32|int16.*scale.*imad|use_int_weight_scale|(?:q4_0|w4a8).*i2fp.*ffma|absmax\s*/\s*1024"),
        (),
        {
            "per-channel-int16-imad-group-scale-fold-and-overflow-bounds": 9,
            "hw-ldsm-s4-to-s8-and-s2-to-s4-unpack-and-disasm-trap": 4,
        },
    ),
    (
        re.compile(r"mxfp4.*(?:int8|prmt|e8m0|spread|kscalek\s*=\s*0|macro.?128)|e8m0.*(?:spread|clamp|octave)"),
        (),
        {
            "load-gated-mxfp4-to-int8-prmt-zero-kscale-fold": 9,
            "nvfp4-vs-mxfp4-scale-encoding-and-layout-cliff": 5,
        },
    ),
    (
        re.compile(r"\be0m3\b|\be3m4\b|omma.*0x47f|scale_vec::4x|sm_?120a?.*imma\.s4|sm_?107"),
        (),
        {
            "blackwell-sm120-omma-e0m3-and-qmma-e3m4-uniform-int4-replacement": 9,
            "sm89-sm90-sm100-sm120-cross-rung-execution-cliffs": 5,
        },
    ),
    (
        re.compile(r"cvt\.pack\.sat|f2ip\.s8|__reduce_max_sync|\bredux\.max\b|uint_to_int|swar.*(?:unpack|subbyte|borrow)"),
        (),
        {
            "swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant": 8,
            "sass-lsu-shfl-vs-lds-and-rf-parity-rules": 4,
        },
    ),
    (
        re.compile(r"tokens_per_expert|evict_weights_first|(?:split.?k|stream.?k).*(?:5120|short.?k|m\s*<=?\s*16)|sm_?120.*(?:tma|indexed)"),
        (),
        {
            "moe-dynamic-evict-first-and-short-k-splitk-cutoff": 8,
            "ldg-ef-streaming-only-forbid-batched-imma": 5,
        },
    ),
    (
        re.compile(r"stream.?k.*(?:lock|spin|atomic|m\s*=\s*1)|m\s*=\s*1.*(?:block_m\s*=\s*16|stream.?k|mma).*dram"),
        (),
        {
            "m1-decode-mma-streamk-spinlock-vs-dp4a-warp-gemv-anti": 9,
            "ldg-ef-streaming-only-forbid-batched-imma": 4,
        },
    ),
    (
        re.compile(r"flatk16b|flat_weight|k_bytes\s*/\s*16|w_swizzle|zero.?swizzle.*weight|64\s*b/row.*swizzle"),
        (),
        {
            "flat-k16b-zero-swizzle-weight-layout-orthogonal-gemv-and-imma": 9,
            "ldsm-x4-sts128-swizzle-phase-and-cp-async-zerofill": 5,
        },
    ),
    (
        re.compile(r"l2::cache_hint|cp_async_evict_first|mispredicat.*tma|mbarrier\.try_wait|suspend_time_hint|fence\.mbarrier_init"),
        (),
        {
            "ptxas-sm90-cp-async-cache-hint-and-tma-mispredication-traps": 9,
            "clc-work-stealing-and-mbarrier-race-traps": 5,
        },
    ),
    (
        re.compile(r"raster_group_m|stream_k_merge_divisor|kstreamkblockalignment|ballot_sync.*expert|expert_m_block_offset"),
        (),
        {
            "l2-bounded-raster-group-m-and-streamk-wave-merge-divisor": 9,
            "moe-dynamic-evict-first-and-short-k-splitk-cutoff": 4,
        },
    ),
    (
        re.compile(r"exp_offset|kexpoffset|construct_quanted_value|m3bfloat16|bar\.sync.*fwht|named.*bar.*hadamard"),
        (),
        {
            "subbyte-exp-offset-hoisting-nonpow2-unpack-and-named-bar-fwht": 9,
            "swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant": 5,
        },
    ),
    (
        re.compile(r"nvrtc.*pch|--create-pch|nvrtcsetpchheapsize|libnvrtc-builtins|tune.?batch.*compile"),
        (),
        {
            "nvrtc-pch-persistent-worker-for-fast-kernel-tuning": 9,
        },
    ),
    (
        re.compile(r"mufu\.rcp|rcp\.approx|mufu\.rsq|rsqrt\.approx|0x7ef311c2|0x5f375|sfu_or_epilogue_bound|sfu_mufu_offload|xu_pipe"),
        (),
        {
            "magic-rcp-and-rsqrt-fma-nr-sfu-offload": 14,
            "cody-waite-fma-exp2-offload-zero-f2i": 6,
            "mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti": 6,
        },
    ),
    (
        re.compile(r"mufu\.tanh|tanh\.approx|ex2\.approx\.f16x2|tanh\.approx\.f16x2|mufu\.lg2|mufu\.sin|mufu\.cos|silu.*ex2"),
        (),
        {
            "mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti": 14,
            "epilogue-transcendental-lowering": 5,
        },
    ),
    (
        re.compile(r"ozaki.?2|ozaki.*crt|coprime.*modul|centered.*mod|x\s*%\s*25[0-9]|imad\.hi.*mod|12582912.*mod"),
        (),
        {
            "ozaki2-crt-coprime-moduli-and-fma-magic-mod-reduction": 9,
            "ozaki-unsigned-subleading-slices-and-esc-adaptive-precision": 5,
        },
    ),
    (
        re.compile(r"unsigned.*slice|sub.?leading.*slice|exponent.*span|\bu8\.u8\b|\bs8\.u8\b|\bu8\.s8\b|\bimma_u8\b|\bsatfinite\b|int32.*wraparound|wraparound.*int32"),
        (),
        {
            "ozaki-unsigned-subleading-slices-and-esc-adaptive-precision": 9,
            "int8-imma-magic-bias-fp32-epilogue": 4,
            "per-channel-int16-imad-group-scale-fold-and-overflow-bounds": 4,
        },
    ),
    (
        re.compile(r"zero[- ]?point|asymmetric.*(?:u8|int8|q4)|requant(?:iz|e)?.*(?:imma|u8|s8|zero|int32)|(?:u8\.s8|u8\.u8).*?(?:0x4b400000|magic.?bias)"),
        (),
        {
            "ozaki-unsigned-subleading-slices-and-esc-adaptive-precision": 8,
            "int8-imma-magic-bias-fp32-epilogue": 6,
            "swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant": 6,
            "affine-q4-group-factoring-cancellation-and-f32-divide-provenance": 5,
            "hw-ldsm-s4-to-s8-and-s2-to-s4-unpack-and-disasm-trap": 4,
        },
    ),
    (
        re.compile(r"\bf2i\b|\bi2f\b|vq_mufu.*(?:f2i|i2f)|vimnmx3|viaddmnmx|fmnmx3|ffma2|fadd2|fma\.f32x2"),
        (),
        {
            "sm90-sm100-sass-pipe-shortcuts-f2ip-vimnmx3-ffma2": 9,
            "mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti": 5,
        },
    ),
]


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
        or cat.startswith("AUDIT_FP_MAT_")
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
    elif cat == "AUDIT_DEAD_CODE":
        ops.update({"campaign.method", "kernel.hygiene"})
        bns.update({"measurement", "dispatch-fallback"})
        kws.update({"dead", "revert"})

    # Offload / lookup / paged PCIe domain boosts inside system categories
    if re.search(r"offload|prefetch|deadline|nvme|lru_plan|hidraft|engram|ngram|lookup", blob):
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
        bns.update({"occupancy", "compute-bound"})
        kws.update({"tile", "quantization", "bm32", "bm64", "downshape", "occupancy"})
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
        kws.update({"grid", "split-k", "split-kv", "wave", "makespan", "split_dv", "bn"})
    if "memory_bw_bound" in blob:
        bns.add("memory-bandwidth")
        kws.update({"bandwidth", "roofline", "bytes", "quant", "reuse"})
    if "memory_latency_bound" in blob:
        bns.update({"memory-latency", "occupancy"})
        kws.update({"latency", "prefetch", "warp", "occupancy", "planar"})
    if "uncoalesced_global" in blob or "sparse_global_st" in blob:
        ops.add("cuda.kernel")
        if re.search(r"attn|k5v5|bmma|split|merge|part_ml", blob):
            ops.add("attention.decode")
        if re.search(r"dp4a|q8_1|mmvq|gemv|pascal", blob):
            ops.add("gemm.projection")
        bns.update({"memory-bandwidth", "memory-latency", "smem-bank-conflict"})
        kws.update({"coalesc", "faial-cost", "ldg", "split-kv", "merge", "part_ml", "soa", "planar", "q8_1"})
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
        kws.update({"occupancy", "register", "cta", "smem", "split_dv", "stages", "carveout", "cp.async"})
    if "ungraphed_host_launch" in blob:
        ops.add("e2e.pipeline")
        bns.update({"launch-overhead", "host-sync"})
        kws.update({"graph", "capture", "launch"})

    # Kernel / operator name inference
    if re.search(r"attn|sdpa|flash|k5v5|bmma_kv|kv_cache|kv_store|part_ml|split_kv|splitkv", blob):
        ops.update({"attention.decode", "attention.prefill", "attention.sdpa", "kv-cache", "kv_cache.write"})
        kws.update({"kv", "attention", "sdpa", "split-kv", "softmax"})
    if re.search(r"gemm|gemv|proj|linear|matmul|lm_head|head_|ffn|mlp|swiglu|geglu|gate_up|down|imma|u4s4|s4s4|ptq1|pq2|ternary|trellis|dp4a|bmma|mxfp4|nvfp4|trit_verify|outer_gemv", blob):
        ops.update({"gemm.projection", "elementwise.epilogue", "mlp.activation", "cuda.kernel"})
        kws.update({"gemm", "gemv", "epilogue", "head", "argmax"})
    if re.search(r"\bgdn\b|gdn_|ssm|conv1d|kda|recur|wy_factor|wy_apply|kkt_solve|chunk_prepare|pk_dn_|split_dv|ozaki", blob):
        ops.update({"gdn.recurrent", "gdn.prefill", "linear_attention.recurrent_state", "linear_attention.prefill", "linear_attention.recurrent"})
        kws.update({"gdn", "state", "rollback", "ozaki", "wy"})
    if re.search(r"\bmoe\b|expert|router|route|group_coalesce|lru_plan", blob):
        ops.update({"moe.grouped-gemm", "moe.combine", "moe.activation", "moe.offload"})
        kws.update({"moe", "expert", "grouped", "offload"})
    if re.search(r"birkhoff|sinkhorn|\bmhc\b|hc_pre|hc_post|hc_r3", blob):
        ops.update({"residual.hyper_connection", "rmsnorm.residual_fused"})
        kws.update({"birkhoff", "sinkhorn", "mhc", "hc_", "warp", "shfl"})
    if re.search(r"engram|ngram|lookup_table|conditional_memory", blob):
        ops.update({"embedding.lookup", "e2e.pipeline"})
        kws.update({"lookup", "ngram", "prefetch", "deadline"})
    if re.search(r"rms|layernorm|layer_norm|welford|norm|fwht|hadamard|resadd|residual", blob):
        ops.update({"rmsnorm", "rmsnorm+rope", "rmsnorm.residual_fused"})
        kws.update({"norm", "residual", "fwht", "hadamard", "welford", "variance"})
    if re.search(r"\brope\b|rotary", blob):
        ops.update({"rope", "rmsnorm+rope"})
        kws.update({"rope", "rotary"})
    if re.search(r"spec|draft|verify|tree_|mtp|suffix|pld|trit_verify|dflash|hidraft|opq|eagle|\btau\b|temp=0|nspec|loop_?spec|loop_?cache|loop_?max|looped", blob):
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


# Canonical architectural op classification for top-8 hot kernels in triage/manifest/advise
OP_ARCHITECTURAL_RECIPES: dict[str, dict[str, list[str]]] = {
    "attention.verify": {
        "win": [
            "multiquery-imma-single-kv-read",
            "bmma-1bit-coarse-kv-prefilter",
            "split-kv-makespan-heuristic-and-warp-parallel-merge",
        ],
        "anti": [
            "attention-decode-kernel-swap",
            "attn-backend-gputime-under-graph",
        ],
    },
    "attention.reduce": {
        "win": [
            "split-kv-makespan-heuristic-and-warp-parallel-merge",
            "adaptive-split-k-kv-only-when-sm-starved",
        ],
        "anti": [
            "attention-decode-kernel-swap",
        ],
    },
    "gemm.quant": {
        "win": [
            "flat-k16b-zero-swizzle-weight-layout-orthogonal-gemv-and-imma",
            "zero-fp16-int32-smem-epilogue-fusion",
        ],
        "anti": [
            "imad-wide-hi-vs-ffma-int-pipe-tradeoff",
            "smem-lut-variable-bitstream-and-bmma-pq-ge8-anti",
        ],
    },
    "ssm.gdn": {
        "win": [
            "non-mutating-deferred-state-rollback",
            "gdn-wy-m16-smem-cliff-and-split-dv-waves",
            "gdn-deferred-replay-conv-ring-and-bank-parity",
        ],
        "anti": [
            "broad-q8-dp4a-decode-short-prompt-kl-trap",
        ],
    },
    "lm_head": {
        "win": [
            "device-side-lm-head-k-sliced-and-suffix-cache",
            "certified-quantized-screen-for-exact-argmax",
        ],
        "anti": [
            "speculative-small-model-tau-ceiling-and-sampling-bias",
            "tied-embedding-output-only-gptq-misses-input-consumer",
        ],
    },
}


def classify_kernel_op(kernel_name: str) -> str | None:
    """Classify a GPU kernel short name into a canonical architectural op class for KB auto-binding."""
    s = str(kernel_name or "").lower()
    if not s:
        return None
    if re.search(r"(?:split_?kv|attn|part_ml|merge_sink).*(?:reduce|merge)|(?:reduce|merge).*(?:split_?kv|attn|part_ml)", s):
        return "attention.reduce"
    if re.search(r"lm_head|unembed|argmax|logit_rect|vocab", s):
        return "lm_head"
    if re.search(r"attn|split_?kv|k5v5|bmma_kv|kv_score|kv_select|sdpa|flash_attn|flashattn", s):
        return "attention.verify"
    if re.search(r"\bgdn\b|gdn_|lstate|wy_factor|wy_apply|kkt_solve|chunk_prepare|conv1d|ssm|kda|recur|pk_dn_|split_dv", s):
        return "ssm.gdn"
    if re.search(r"gemm|gemv|imma|dp4a|trit|ptq1|q4_k|q6_k|q8_0|w8a8|w4a8|mxfp4|nvfp4|moe.*(?:w1|w2|group)|ffn|mlp|proj|linear|matmul", s):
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

    scored_try: list[tuple[int, int, dict[str, str]]] = []
    scored_anti: list[tuple[int, int, dict[str, str]]] = []
    fw = framework.strip().lower()

    for r in recipes:
        if not _backend_matches(r["backend"], backend):
            continue
        r_blob = f"{r['id']} {r['hook']}".lower()
        if fw == "native" and r["source"] != "core" and PYTORCH_ONLY_RE.search(r_blob):
            continue
        score = 0
        r_op = r["op"].lower()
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

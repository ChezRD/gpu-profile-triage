"""Canonical KB bottleneck aliases, recipe affinity rule table, and op architectural checklists."""
from __future__ import annotations

import re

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
        re.compile(r"audit_imad_wide_hi|imad_wide_hi|imad\.wide|imad\.hi"),
        (),
        {
            "imad-wide-hi-vs-ffma-int-pipe-tradeoff": 12,
            "int8-imma-magic-bias-fp32-epilogue": 4,
        },
    ),
    (
        re.compile(r"audit_sfu_mufu_offload|sfu_mufu_offload|sfu_or_epilogue_bound"),
        (),
        {
            "magic-rcp-and-rsqrt-fma-nr-sfu-offload": 10,
            "cody-waite-fma-exp2-offload-zero-f2i": 9,
            "mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti": 8,
            "sm90-sm100-sass-pipe-shortcuts-f2ip-vimnmx3-ffma2": 6,
        },
    ),
    (
        re.compile(r"audit_fp_bitcast_storage_smuggling|fp_bitcast_storage_smuggling"),
        (),
        {
            "zero-fp16-int32-smem-epilogue-fusion": 10,
            "int8-imma-magic-bias-fp32-epilogue": 6,
        },
    ),
    (
        re.compile(r"uncoalesced_global_ld|faial_cost_ua_uncoalesced"),
        (),
        {
            "planar-transposed-q8-act-and-sm61-cg-bypass": 9,
            "vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap": 8,
            "dynamic-slice-alignment-elision-and-store-scalarization-anti": 7,
        },
    ),
    (
        re.compile(r"tile_quantization_suspect"),
        (),
        {
            "attention-tile-quantization-not-bandwidth": 10,
            "small-m-cta-downshape-can-remove-latency-hiding": 8,
            "sub-4bit-sm-starved-tile-and-splitk-balance": 6,
        },
    ),
    (
        re.compile(r"ncu_tiny_first_launch_suspect"),
        (),
        {
            "measure-component-ceiling-before-optimizing": 9,
            "growing-window-ramp-cost-is-first-touch": 8,
        },
    ),
    (
        re.compile(r"l2_reuse_dominant"),
        (),
        {
            "ldg-ef-streaming-only-forbid-batched-imma": 9,
            "l2-persisting-access-window-hitratio-and-ctx-reset": 8,
        },
    ),
    (
        re.compile(r"sync-0[1-4]|__syncthreads|__syncwarp|named_bar"),
        (),
        {
            "cuda-syncthreads-syncwarp-its-and-named-barriers": 10,
        },
    ),
    (
        re.compile(r"sync-0[56]|mbarrier_try_wait|volatile_flag_spin|cp_async_missing_wait"),
        (),
        {
            "ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync": 10,
            "compute-sanitizer-cp-async-and-divergent-sync-hazards": 6,
        },
    ),
    (
        re.compile(r"sync-07|grid_sync_without_coop|l1_wipe_in_spin_loop"),
        (),
        {
            "inter-cta-forward-progress-coop-grid-sync-and-verifier-matrix": 10,
            "megakernel-grid-barrier-cctl-ivall-vs-cuda-graph-conditionals": 8,
        },
    ),
    (
        re.compile(r"icache_fetch_stall|icache_bloat|stall_no_instruction|no_instruction|pragma.?unroll|unroll-0[12]|scalar.?replacement|\bsra\b.*spill|spill_bound|local_mem_spill"),
        (),
        {
            "pragma-unroll-sra-mlp-icache-rf-and-smem-rules": 10,
            "zero-stack-local-spill-ban": 4,
            "ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap": 3,
        },
    ),
    (
        re.compile(r"kv_gqa_multi_read"),
        (),
        {
            "multiquery-imma-single-kv-read": 12,
            "direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification": 10,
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
        re.compile(r"(?:float\s*\[|\bpad\b|sts\.128|fp32.?tile).*?(?:bank|conflict|uncoalescedshared|smem)|(?:bank|conflict|uncoalescedshared).*?(?:sts\.128|fp32.?tile)"),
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
        re.compile(r"(?:gdn|delta_?net|linear_?attn|householder|\bwy\b|kkt_solve|recurrent_?state)"),
        (),
        {
            "gdn-wy-m16-smem-cliff-and-split-dv-waves": 4,
            "gdn-wy-fp32-smem-boundary-and-tri-alias": 3,
            "gdn-algebraic-gate-factoring-and-decay-truncation": 3,
            "ozaki3-and-split-fp16-for-high-dynamic-range-recurrence": 3,
        },
    ),
    (
        re.compile(r"(?:gdn|delta_?net|linear_?attn|\bwy\b).*?(?:sm_starved|occupancy|waves|barrier)|(?:sm_starved|occupancy|waves|barrier).*?(?:gdn|delta_?net|linear_?attn|\bwy\b)"),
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
        re.compile(r"(?:attn|attention|split_?kv|kv_decode|sdpa).*?(?:sm_starved|partial_wave|sparse_global_st|uncoalesced_global|waves|occupancy)|(?:sparse_global_st|uncoalesced_global|sm_starved).*?(?:attn|attention|split_?kv|kv_decode|sdpa)"),
        (),
        {
            "split-kv-makespan-heuristic-and-warp-parallel-merge": 7,
            "adaptive-split-k-kv-only-when-sm-starved": 4,
        },
    ),
    (
        re.compile(r"(?:kv|fp4|nvfp4|int4|softmax).*?(?:hadamard|fwht|rotat|mean|quant|underflow|exponent.?shift)|(?:hadamard|fwht).*?kv"),
        (),
        {
            "kv-hadamard-rotation-requires-k-mean-removal-first": 6,
            "kv-collinearity-gate-for-dual-regime-rotation": 4,
            "underflow-aware-p-exponent-shift-for-lowbit-pv": 4,
            "dual-residual-query-stacked-mma-for-4bit-attn": 3,
        },
    ),
    (
        re.compile(r"(?:moe|expert|route|router|hist|coalesce).*?(?:atom|atomicmin|atomicadd|atomicexch|coheren|barrier)|(?:atom|atomicmin|atomicadd|atomicexch).*?(?:moe|expert|route|router|coalesce)"),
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
        re.compile(r"(?:ternary|5-?trit|sub-?4bit|int2|int3).*?(?:sm_starved|waves|grid|occupancy)|(?:sm_starved|waves).*?(?:ternary|gemm|imma|u4s4|q4k)"),
        (),
        {
            "sub-4bit-sm-starved-tile-and-splitk-balance": 6,
        },
    ),
    (
        re.compile(r"(?:trit|ternary|5-?trit|sub-?4bit|bmma).*?(?:mio|compute|unpack|lut|div|imma|dp4a)"),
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
        re.compile(r"(?:imma|dp4a|gemm|ternary).*?(?:i2f|f2i|epilogue|sfu_or_epilogue|short_scoreboard|imad\.wide|imad\.hi|mufu)|(?:sfu_or_epilogue|short_scoreboard|mio_throttled)"),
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
        re.compile(r"birkhoff|sinkhorn|\bmhc\b|hyper.?connection"),
        (),
        {
            "mhc-birkhoff-3d-dual-newton-warp-registers": 7,
            "hc-pre-rmsnorm-mul-register-fusion": 6,
        },
    ),
    (
        re.compile(r"(?:speculat|draft|tree|mtp|suffix|block.?diffusion).*?(?:cliff|tile|verify|vocab|kv|accept|quant|launch|bridge|anchor|stream|lattice|tree)"),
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
        re.compile(r"(?:looped|cyclic.?kv|wavefront).*?(?:kv|loop|gemv)|ldg\.e\.u16|i2fp\.f32"),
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
        re.compile(r"(?:tau|temp=0|sampling|greedy).*?(?:speculat|draft|accept|regress|ceiling)|(?:speculat|draft).*?(?:tau|temp=0|sampling|greedy)"),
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
            "mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti": 16,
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
    (
        re.compile(r"1\s*cta/sm|2\s*ctas?/sm|barrier.?stagger|occupancy.?staircase|dead.?zone.*reg|theoreticaloccupancy|warps/smsp|1\s*w/smsp|2\s*w/smsp"),
        (),
        {
            "smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering": 12,
            "ncu-multipipe-stall-to-lever-balance-matrix": 5,
        },
    ),
    (
        re.compile(r"warp.?specializ|setmaxnreg|named.?bar.*ping.?pong|ping.?pong.*(?:bar\.sync|wgmma|cta)|producer.?consumer.*warp|frag0|frag1|register.?double.?buffer"),
        (),
        {
            "warp-specialization-pingpong-ada-named-bar-vs-hopper-setmaxnreg": 12,
            "smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering": 5,
        },
    ),
    (
        re.compile(r"wave.?quant|tail.?wave|eta_sm|lpt.*(?:sched|causal|reverse)|reverse.*(?:causal|tile).*sched|hi\+lo|folded.*pair|two.?tile.*stream.?k"),
        (),
        {
            "wave-quantization-sm-quantum-lpt-and-hybrid-streamk": 12,
            "l2-bounded-raster-group-m-and-streamk-wave-merge-divisor": 5,
        },
    ),
    (
        re.compile(r"stall_not_selected|stall_math_pipe_throttle|stall_short_scoreboard|stall_lg_throttle|multi.?pipe.*balanc|issueslotutilization|reg_limited_issue_stall"),
        (),
        {
            "ncu-multipipe-stall-to-lever-balance-matrix": 9,
            "smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering": 8,
            "consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma": 5,
        },
    ),
    (
        re.compile(r"pcie_small_slice_fragmentation|4\s*kib.*(?:pad|align)|page_pad_waste|dram.?less.*(?:nvme|ssd|fsync)|l-?3.*prefetch|nvme_tail_ratio|prefetch_headroom"),
        (),
        {
            "kv-page-4kib-alignment-and-tiered-dramless-nvme-l3-prefetch": 12,
            "hierarchical-kv-offload-layer-first-vs-page-first-pcie-dma-coalescing": 8,
            "nvme-moe-streaming-buffered-vs-odirect-btrfs-zstd-and-tmpfs-traps": 5,
        },
    ),
    (
        re.compile(r"adaptive.*(?:cache.*price|residency.*bonus)|update_price|directory.?payload.?split|score_resident|lru.*(?:dedup|smem.*hash)"),
        (),
        {
            "sparse-kv-adaptive-cache-price-bonus-and-directory-payload-split": 12,
            "kv-page-4kib-alignment-and-tiered-dramless-nvme-l3-prefetch": 6,
        },
    ),
    (
        re.compile(r"partial_sector_global_ld|r_cap.*rep|direct.*quantized.*q|sm_q.*eliminat|zero.?smem.*q|bytes/sector=2[0-5]"),
        (),
        {
            "direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification": 12,
            "vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap": 6,
        },
    ),
]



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
    "moe.grouped": {
        "win": [
            "moe-warp-match-aggregated-routing-atomics",
            "moe-masked-grouped-gemm-block-m-by-expected-m",
            "moe-dynamic-evict-first-and-short-k-splitk-cutoff",
        ],
        "anti": [
            "m1-decode-mma-streamk-spinlock-vs-dp4a-warp-gemv-anti",
            "imad-wide-hi-vs-ffma-int-pipe-tradeoff",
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


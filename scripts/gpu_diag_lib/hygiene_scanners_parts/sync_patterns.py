"""Compiled regex patterns for CUDA sync, MMA, SMEM, memory, and graph hygiene scanners."""
from __future__ import annotations

import re

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_PTX_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)

_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
_PP_IF_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
_PP_ELIF_ELSE_RE = re.compile(r"^\s*#\s*(?:elif|else)\b")
_PP_ENDIF_RE = re.compile(r"^\s*#\s*endif\b")
_DISTINCT_ROLE_RE = re.compile(r"DISTINCT_KERNEL_ROLE\s*\(\s*reason\s*=\s*([^)]{15,})\)")
_HARDCODED_SPLIT_DEF_RE = re.compile(
    r"(?:^\s*#\s*define\s+([A-Za-z0-9_]*SPLIT[A-Za-z0-9_]*)\s+(\d+)\b"
    r"|\b(?:static\s+)?(?:constexpr|const)\s+(?:int|uint32_t|unsigned)\s+([A-Za-z0-9_]*(?:split|exact_ctas|max_tiles)[A-Za-z0-9_]*)\s*=\s*(?:[^;\n]*\?\s*)?(\d+)\b)",
    re.IGNORECASE,
)
_CAP_NAME_SUFFIX_RE = re.compile(r"(?:_MAX|Max|_CAP|Cap|_LIMIT|Limit|_BUDGET|Budget)$")
_CEIL_DIV_RE = re.compile(r"^\(\s*\d+\s*\+\s*\d+\s*\)\s*/\s*\d+$")
_LAUNCH_MAGIC_OK_RE = re.compile(r"LAUNCH_MAGIC_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_DYNAMIC_LAUNCH_TOK_RE = re.compile(
    r"\b(?:sm_?count|sms|gpu_?profile|policy|makespan|n_?splits|splits|pos_?ptr|m_?ptr|"
    r"blockDim|gridDim|sizeof|kBlock|kThreads|kTile|kWarps|kGQA|kNH|kNKV|ATTN_HD|HIDDEN|VOCAB|"
    r"n_?[a-z0-9_]+|num_[a-z0-9_]+|batch|seq|rows|cols|heads|layers|tiles|chunks|blocks|grid|"
    r"M|N|K|T|B|E|H|D|L|S|n|m|k)\b"
)
_PURE_NUMERIC_EXPR_RE = re.compile(r"^[\s0-9()+\-*/%uUlLxXa-fA-F]+$")
_RUNG_DIR_RE = re.compile(r"/(r\d+[a-z]?_[a-z0-9_]+)/")
_DEAD_HELPER_OK_RE = re.compile(r"(?:DEAD_HELPER_OK|FORWARD_API)\s*\(\s*reason\s*=\s*[^)]{15,}\)")

_SYNC_ASM_OK_RE = re.compile(r"SYNC_ASM_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SYNC_PDL_OK_RE = re.compile(r"SYNC_PDL_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SYNC_MASK_OK_RE = re.compile(r"SYNC_MASK_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SYNC_MBAR_OK_RE = re.compile(r"SYNC_MBAR_LOOP_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_COOP_LAUNCH_OK_RE = re.compile(r"COOP_LAUNCH_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_BAR_SYNC_ALIGNED_OK_RE = re.compile(r"BAR_SYNC_ALIGNED_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SUBGROUP_MASK_OK_RE = re.compile(r"SUBGROUP_MASK_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_IEEE_RCP_OK_RE = re.compile(r"IEEE_RCP_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_PAGEABLE_OK_RE = re.compile(r"PAGEABLE_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SUBWARP_MAX_OK_RE = re.compile(r"SUBWARP_MAX_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_COMPILER_NAME_OK_RE = re.compile(r"COMPILER_NAME_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_MMA_SP_OK_RE = re.compile(r"MMA_SP_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_MMA_M8N8K4_OK_RE = re.compile(r"MMA_M8N8K4_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_WARPID_OK_RE = re.compile(r"WARPID_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_MATCH_BITWISE_OK_RE = re.compile(r"MATCH_BITWISE_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SMEM_LOCAL_OK_RE = re.compile(r"SMEM_LOCAL_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_DP4A_SIGNED_OK_RE = re.compile(r"DP4A_SIGNED_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_ZEROCOPY_OK_RE = re.compile(r"ZEROCOPY_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_MAGIC_BIAS_FP16_OK_RE = re.compile(r"MAGIC_BIAS_FP16_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_MALLOC_ASYNC_FREE_OK_RE = re.compile(r"MALLOC_ASYNC_FREE_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_LDG_MUTABLE_OK_RE = re.compile(r"LDG_MUTABLE_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_MAX_DYN_SMEM_OK_RE = re.compile(r"MAX_DYN_SMEM_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_FP16_INF_MASK_OK_RE = re.compile(r"FP16_INF_MASK_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_GRAPH_UPDATE_KEYED_OK_RE = re.compile(r"GRAPH_UPDATE_KEYED_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_CUDA_MALLOC_ASYNC_RE = re.compile(
    r"\bcudaMalloc(?:FromPool)?Async\s*\(\s*(?:(?:reinterpret_cast|static_cast)\s*<[^>]+>\s*\(\s*|\([^)]*\)\s*)*&\s*([A-Za-z_][A-Za-z0-9_]*)\b"
)
_CUDA_FREE_SYNC_RE = re.compile(
    r"\bcudaFree\s*\(\s*(?:(?:reinterpret_cast|static_cast)\s*<[^>]+>\s*\(\s*|\([^)]*\)\s*)*([A-Za-z_][A-Za-z0-9_]*)\s*\)"
)
_LDG_CALL_RE = re.compile(r"\b__ldg\s*\(")
_SET_MAX_DYN_SMEM_RE = re.compile(
    r"\bcudaFuncSetAttribute\s*\([^;\n]*\bcudaFuncAttributeMaxDynamicSharedMemorySize\b"
)
_FP16_INF_BITWISE_OR_RE = re.compile(
    r"\(\s*[^;()\n|]+\|\s*[^;()\n|]+\)\s*&\s*0x7[cC]00[uU]?\b"
)
_GRAPH_EXEC_UPDATE_RE = re.compile(r"\bcudaGraphExecUpdate\s*\(")
_GRAPH_KEY_GUARD_RE = re.compile(
    r"(?:\b[A-Za-z0-9_]*(?:kind|key|hash|sig|tag|mode|shape|bucket|variant|topology)[A-Za-z0-9_]*\s*(?:!=|==)"
    r"|(?:!=|==)\s*[A-Za-z0-9_]*(?:kind|key|hash|sig|tag|mode|shape|bucket|variant|topology)[A-Za-z0-9_]*\b)",
    re.IGNORECASE,
)
_STMT_CHECKED_PREFIX_RE = re.compile(r"(?:[=(,]|&&|\|\||!|\breturn\s+|\bif\s*\()\s*$")
_DP4A_UNSIGNED_BIAS_RE = re.compile(r"\b(?:0x40404040|0x8100|0x6400|0x83[dD][cC][dD]12[dD])[uU]?\b", re.IGNORECASE)
_PRMT_SIGNREP_SEL_RE = re.compile(r"\bprmt\.b32\b[^;]*\b(?:0x8880|0x9991|0x[aA]{3}2|0x[bB]{3}3)[uU]?\b", re.IGNORECASE)
_MAGIC_BIAS_4B40_RE = re.compile(r"\b0x4[bB]400000[uU]?\b")
_TPL_HEADER_RE = re.compile(r"\btemplate\s*<")
_PTX_MMA_SP_K32_F16_PSEL_RE = re.compile(
    r"\bmma\.sp(?:::ordered_metadata)?\.sync\.aligned\.m16n8k32\.row\.col\.(?:f32|f16)\.(?:f16|bf16)\.(?:f16|bf16)\.(?:f32|f16)\b[^;]*,\s*(0x[0-9a-fA-F]+|\d+)\s*;"
)
_PTX_MMA_SP_LONG_PSEL_RE = re.compile(
    r"\bmma\.sp(?:::ordered_metadata)?\.sync\.aligned\.(?:m16n8k64\.row\.col\.(?:s32\.(?:s8|u8)\.(?:s8|u8)\.s32|f32\.(?:e4m3|e5m2)\.(?:e4m3|e5m2)\.f32)|m16n8k128\.row\.col\.s32\.(?:s4|u4)\.(?:s4|u4)\.s32)(?:\.satfinite)?\b[^;]*,\s*(0x[0-9a-fA-F]+|\d+)\s*;"
)
_PTX_MMA_M8N8K4_SW_RE = re.compile(
    r"\bmma\.sync\.aligned\.m8n8k4\.(?:row|col)\.(?:row|col)\.(?:f32|f16)\.(?:f16|bf16)\.(?:f16|bf16)\.(?:f32|f16)\b"
)
_PTX_ATOM_SHARED_SYS_RE = re.compile(
    r"\batom(?:\.[a-z0-9_]+)*(?:\.shared(?:\.[a-z0-9_]+)*\.sys|\.sys(?:\.[a-z0-9_]+)*\.shared)\b"
)
_PTX_WARPID_RE = re.compile(r"%warpid\b|\bSR_WARPID\b")
_SHFL_UP_DOWN_LIT_RE = re.compile(
    r"\b(__shfl_(?:up|down)_sync)\s*\(\s*[^,;\n]+,\s*[^,;\n]+,\s*(0x[0-9a-fA-F]+|\d+)[uU]?\s*,\s*(0x[0-9a-fA-F]+|\d+)[uU]?\s*\)"
)
_SHFL_XOR_LIT_MASK_RE = re.compile(
    r"\b__shfl_xor_sync\s*\(\s*(0x[0-9a-fA-F]+|\d+)[uU]?\s*,"
)
_MATCH_SYNC_CALL_RE = re.compile(
    r"\b(__match_(?:any|all)_sync)\s*\(\s*[^,;\n]+,\s*([^,);\n]+)"
)
_FLOAT_VAR_DECL_RE = re.compile(
    r"\b(?:const\s+)?(?:float|double)\s+(?:[A-Za-z_][A-Za-z0-9_]*\s*(?:=\s*[^,;]+)?,\s*)*([A-Za-z_][A-Za-z0-9_]*)\b"
)
_FLOAT_CAST_OR_LIT_RE = re.compile(
    r"\b(?:static_cast|reinterpret_cast)\s*<\s*(?:float|double)\s*>|\(\s*(?:float|double)\s*\)|\b\d+\.\d+[fF]?\b"
)
_MMA_TP_CHECKED_RE = re.compile(r"MMA_THROUGHPUT_CHECKED\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_MMA_TP_PRAGMA_RE = re.compile(r"^\s*#\s*pragma\s+nv_mma_throughput\b", re.MULTILINE)
_MMA_OP_USAGE_RE = re.compile(
    r"\b(?:mma\.sync|wgmma\.mma_async|tcgen05\.mma|imma_swapab_|imma_s4_|s4_swapab_|attn_prefill_flash|ozaki[23]_.*gemm)\b"
)
_ANON_NS_RE = re.compile(r"\bnamespace\s*\{")
_CUB_SWEEP_SUBS = ("sweepKernel", "SweepKernel", "KeyKernel", "RegionKernel")
_FRCP_RN_RE = re.compile(r"\b__frcp_rn\s*\(")
_PAGEABLE_ALLOC_RE = re.compile(
    r"(?:\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\([^)]+\)\s*)?(?:std::)?(?:malloc|calloc|realloc)\s*\("
    r"|\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*new\s+[A-Za-z0-9_:<>]+\s*\["
    r"|\bstd::vector\s*<[^;>\n]+>\s+([A-Za-z_][A-Za-z0-9_]*)\b)"
)
_PINNED_ALLOC_RE = re.compile(r"\b(?:cudaMallocHost|cudaHostAlloc|cudaHostRegister)\s*\(\s*(?:\([^)]*\)\s*)*&?\s*([A-Za-z_][A-Za-z0-9_]*)")
_MEMCPY_HOST_RE = re.compile(
    r"\b(cudaMemcpyAsync|cudaMemcpy)\s*\(\s*([^,]+),\s*([^,]+),\s*[^,]+,\s*(cudaMemcpyHostToDevice|cudaMemcpyDeviceToHost)\b"
)
_LOOP_START_RE = re.compile(r"\b(?:for|while)\s*\(")
_SHARED_ARR_NAME_RE = re.compile(r"\b__shared__\s+(?:volatile\s+)?[A-Za-z_][A-Za-z0-9_<>:\s]*\b([A-Za-z_][A-Za-z0-9_]*)\s*\[")
_SHFL_DOWN_MAX_RE = re.compile(
    r"\bfmaxf\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*__shfl_down_sync\s*\(\s*0x[fF]{8}[uU]?\s*,\s*\1\b"
)
_OUTPARAM_ACC_OK_RE = re.compile(r"OUTPARAM_ACC_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SMEM_SHIFT_OK_RE = re.compile(r"SMEM_SHIFT_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_PTX_BAR_SYNC_NAMED_RE = re.compile(r"\bbar(?:\.cta)?\.sync\s+([^,;]+?)\s*,\s*([^;]+?)\s*;")
_SUBGROUP_MASK_SHIFT_DECL_RE = re.compile(
    r"\b(?:uint32_t|unsigned(?:\s+int)?|int|auto)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*[^;\n]*<<\s*\([^;\n]*\b(?:lane|lane_?id|threadIdx\.x)\b"
)
_SHFL_INLINE_LANE_MASK_RE = re.compile(
    r"\b__shfl(?:_xor|_down|_up)?_sync\s*\(\s*[^,\n]*<<\s*\([^,\n]*\b(?:lane|lane_?id|threadIdx\.x)\b"
)
_NOINLINE_OUTPARAM_2D_RE = re.compile(
    r"\b__noinline__\b[^{;]*\([^)]*(?<!const\s)\b(?:float|int|int32_t|uint32_t|__half|nv_bfloat16)\s+[A-Za-z_][A-Za-z0-9_]*\s*\[\s*[^\]]+\]\s*\[\s*[^\]]+\]",
    re.DOTALL,
)
_STATIC_SMEM_DECL_RE = re.compile(r"(?<!extern\s)\b__shared__\s+(?:volatile\s+)?(?!extern\b)[A-Za-z_]")
_EXTERN_SMEM_DECL_RE = re.compile(r"\bextern\s+__shared__\s+([^;\n]+);")
_ALIGN_32PLUS_RE = re.compile(r"\b(?:__align__|alignas)\s*\(\s*(32|64|128|256)\s*\)")
_PDL_WAIT_RE = re.compile(r"\b(?:griddepcontrol\.wait|cudaGridDependencySynchronize)\b")
_PTX_ST_REL_RE = re.compile(r"\bst\.release\.(?:gpu|sys)\b")
_PTX_LD_RELX_RE = re.compile(r"\bld\.relaxed\.(?:gpu|sys)\b")
_ASM_OUT_CONSTRAINT_RE = re.compile(r'"([^"]*)"')
_PTX_DST_OPERAND_RE = re.compile(r"^\s*(?:@!?%\w+\s+)?[a-z][a-z0-9_.]*\s+(?:\{([^}]*)\}|(%\d+))\s*,", re.IGNORECASE)
_PTX_OPERAND_IDX_RE = re.compile(r"%(\d+)\b")
_PTX_SYNC_INSN_RE = re.compile(
    r"\b(?:bar(?:\.cta)?\.(?:sync|arrive|red)|barrier(?:\.(?:cta|cluster))?\.(?:sync|arrive)"
    r"|bar\.warp\.sync|cp\.async\.(?:wait_group|wait_all|commit_group|bulk\.\w+)|mbarrier\.\w+"
    r"|wgmma\.(?:fence|wait_group|mma_async)|tcgen05\.\w+|elect\.sync"
    r"|ldmatrix\.\w+|stmatrix\.\w+|setmaxnreg\.\w+|st\.async\.\w+"
    r"|fence\.(?:proxy|mbarrier_init|sc|acq_rel)|membar\.\w+)\b"
)
_PTX_NAMED_BAR_LIT_RE = re.compile(
    r"\b(?:bar|barrier(?:\.cta)?)\.(sync|arrive)(?:\.aligned)?\s+(\d+)\s*,\s*(\d+)\s*;"
)
_LEGACY_WARP_OP_RE = re.compile(
    r"(?<![A-Za-z0-9_.>:])__(?:shfl|shfl_up|shfl_down|shfl_xor|ballot|any|all)\s*\("
)
_ACTIVEMASK_COLLECTIVE_RE = re.compile(
    r"\b(?:__shfl(?:_up|_down|_xor)?_sync|__ballot_sync|__any_sync|__all_sync"
    r"|__match_(?:any|all)_sync|__reduce_(?:add|min|max|and|or|xor)_sync|__syncwarp)"
    r"\s*\(\s*__activemask\s*\(\s*\)"
)
_MBAR_TRY_WAIT_RE = re.compile(r"\bmbarrier\.try_wait\b|\bptx::mbarrier_try_wait(?:_parity)?\b")
_VOLATILE_VAR_DECL_RE = re.compile(
    r"\bvolatile\s+(?:const\s+)?[A-Za-z_][A-Za-z0-9_:<>\s]*\*+\s*(?:(?:__restrict__|__restrict|restrict|const|volatile)\s+)*([A-Za-z_][A-Za-z0-9_]*)\b"
)
_GRID_SYNC_CALL_RE = re.compile(
    r"\b(?:this_grid\s*\(\s*\)\s*\.sync|grid\.sync|cooperative_groups::sync)\s*\("
)
_GRID_GROUP_VAR_RE = re.compile(
    r"\b(?:(?:[A-Za-z_][A-Za-z0-9_]*::)*grid_group\s+([A-Za-z_][A-Za-z0-9_]*)\b"
    r"|(?:const\s+)?auto\s*&?\s*([A-Za-z_][A-Za-z0-9_]*)\s*"
    r"(?:=\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*this_grid\s*\(\s*\)"
    r"|\{\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*this_grid\s*\(\s*\)\s*\}"
    r"|\(\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*this_grid\s*\(\s*\)\s*\)))"
)


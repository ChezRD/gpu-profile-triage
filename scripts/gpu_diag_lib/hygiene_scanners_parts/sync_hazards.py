"""Static CUDA hygiene scanners: SYNC-01..07, SMEM BC, UNROLL-01..02, dead helpers, TU zoo."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..cuda_ast import parse_cuda_source, prefetch_cuda_asts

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


def _scan_sync_hazards(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Tier 1 static CUDA synchronization guards (SYNC-01..03, 05..07; named-bar ID/mult/NBD delegated to ptxas/faial-nbd/synccheck)."""
    texts = [f.read_bytes().decode("utf-8", errors="replace") for f in files]
    prefetch_cuda_asts(texts)
    for f, txt in zip(files, texts, strict=True):
        orig_lines = txt.splitlines()
        parsed = parse_cuda_source(txt)
        masked = parsed.masked_no_str
        masked_lines = masked.splitlines()
        tu_has_coop_launch = ("cudaLaunchCooperativeKernel" in masked or "cuLaunchCooperativeKernel" in masked)

        # SYNC-01, SYNC-04 (>1024 CTA overflow only — ptxas rejects ID>15 and cnt%32!=0), SYNC-05, SYNC-08, SYNC-09, & SYNC-06 relaxed poll
        tu_has_st_release = any(
            not bool(a.get("is_cpp_api")) and bool(_PTX_ST_REL_RE.search(str(a.get("template") or "")))
            for a in parsed.asms
        )
        for asm_node in parsed.asms:
            raw_tpl = str(asm_node.get("template") or "")
            tpl_str = _PTX_COMMENT_RE.sub(" ", raw_tpl) if raw_tpl else ""
            if not tpl_str.strip():
                continue
            line_no = int(asm_node["line"])
            ctx_lines = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 2)])
            is_cpp_api = bool(asm_node.get("is_cpp_api"))

            # SYNC-01: inline PTX sync/barrier/fence/mbarrier MUST have both `volatile` AND `"memory"` clobber
            if not is_cpp_api:
                m_sync = _PTX_SYNC_INSN_RE.search(tpl_str)
                if m_sync and not _SYNC_ASM_OK_RE.search(ctx_lines):
                    has_volatile = bool(asm_node.get("is_volatile"))
                    has_mem_clobber = bool(re.search(r'"memory"', str(asm_node.get("clobbers") or "")))
                    if not has_volatile or not has_mem_clobber:
                        missing = []
                        if not has_volatile:
                            missing.append("`volatile`")
                        if not has_mem_clobber:
                            missing.append('`"memory"` clobber (`::: "memory"`)')
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "SYNC-01_INLINE_PTX_NO_VOLATILE_OR_MEM_CLOBBER",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": line_no,
                            "snippet": (
                                f"Inline PTX `{m_sync.group(0)}` missing {' and '.join(missing)} "
                                "(compiler may reorder STS/LDS/LDG/STG across barrier)"
                            ),
                        })

                # SYNC-04 (>1024 participant overflow — ptxas does not reject 2048!; bcnt==0 -> BAR.SYNC.DEFER_BLOCKING)
                for mb in _PTX_NAMED_BAR_LIT_RE.finditer(tpl_str):
                    bkind = mb.group(1).lower()
                    bid = int(mb.group(2))
                    bcnt = int(mb.group(3))
                    if bcnt > 1024:
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "SYNC-04_NAMED_BAR_COUNT_EXCEEDS_CTA",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": line_no,
                            "snippet": f"Named barrier `bar.{bkind} {bid}, {bcnt}` exceeds max 1024 threads/CTA (deadlocks silently; ptxas accepts >1024)",
                        })
                    elif bkind == "sync" and bcnt == 0 and not _BAR_SYNC_ALIGNED_OK_RE.search(ctx_lines):
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "SYNC-04_NAMED_BAR_ZERO_DEFER_BLOCKING",
                            "severity": "MEDIUM",
                            "file": str(f),
                            "line": line_no,
                            "snippet": (
                                f"Named barrier `bar.sync {bid}, 0` is silently accepted by ptxas 13.5 and lowered to "
                                "`BAR.SYNC.DEFER_BLOCKING` for all CTA threads -> pass explicit warp-multiple count (or `// BAR_SYNC_ALIGNED_OK(reason=...)`)"
                            ),
                        })

                # SYNC-13: atom.shared.sys.* silently downgraded to plain ATOMS.* by ptxas 13.5 (drops .sys scope)
                m_asys = _PTX_ATOM_SHARED_SYS_RE.search(tpl_str)
                if m_asys and not _SYNC_ASM_OK_RE.search(ctx_lines):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-13_ATOM_SHARED_SYS_DOWNGRADE",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": line_no,
                        "snippet": (
                            f"`{m_asys.group(0)}` is silently accepted by ptxas 13.5 and lowered to plain `ATOMS` "
                            "(shared memory is CTA-local; use `.cta` for shared or `.global.sys` for host/peer visibility)"
                        ),
                    })

                # MMA-01: mma.sp illegal literal psel (m16n8k32 f16/bf16 psel=2/3 compiles in ptxas 13.5 yet traps error 715 on sm_89; k64/k128 only allow psel==0)
                if not _MMA_SP_OK_RE.search(ctx_lines):
                    for m_sp in _PTX_MMA_SP_K32_F16_PSEL_RE.finditer(tpl_str):
                        psel_v = int(m_sp.group(1), 0)
                        if psel_v > 1:
                            counts["sync_hazards"] += 1
                            violations.append({
                                "rule": "MMA-01_MMA_SP_ILLEGAL_PSEL",
                                "severity": "HIGH",
                                "file": str(f),
                                "line": line_no,
                                "snippet": (
                                    f"`mma.sp` `m16n8k32` `f16/bf16` with `psel={m_sp.group(1)}` compiles under ptxas 13.5 "
                                    "but traps `cudaErrorIllegalInstruction (715)` on sm_89 -> restrict `psel` to `0..1`"
                                ),
                            })
                            break
                    for m_spl in _PTX_MMA_SP_LONG_PSEL_RE.finditer(tpl_str):
                        psel_v = int(m_spl.group(1), 0)
                        if psel_v != 0:
                            counts["sync_hazards"] += 1
                            violations.append({
                                "rule": "MMA-01_MMA_SP_ILLEGAL_PSEL",
                                "severity": "HIGH",
                                "file": str(f),
                                "line": line_no,
                                "snippet": (
                                    f"`mma.sp` `k64`/`k128` sparse shape with `psel={m_spl.group(1)}` only permits `psel == 0` on sm_89 "
                                    "(use `psel=0x0` or shorter `k32`/`k64` shape for `psel` in `0..1`)"
                                ),
                            })
                            break

                # MMA-02: m8n8k4.{f16,bf16} software-lowered to FMUL/FFMA by ptxas 13.5 on sm_75+/sm_89 (native HMMA.884 only on Volta sm_70)
                m_m8 = _PTX_MMA_M8N8K4_SW_RE.search(tpl_str)
                if m_m8 and not _MMA_M8N8K4_OK_RE.search(ctx_lines):
                    encl_m8 = next(
                        (g for g in parsed.globals if int(g["line"]) <= line_no <= int(g["end_line"])),
                        None,
                    )
                    encl_h8 = next(
                        (
                            h for h in parsed.helpers
                            if h.get("kind") != "fwd_decl"
                            and int(h["line"]) <= line_no <= (masked.count("\n", 0, int(h["body_end"])) + 1)
                        ),
                        None,
                    )
                    m8_scope = f"{f.name} {(encl_m8 or {}).get('name', '')} {(encl_h8 or {}).get('name', '')}".lower()
                    if not re.search(r"sm_?70|volta|hmma884", m8_scope):
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "MMA-02_M8N8K4_SW_LOWERED",
                            "severity": "MEDIUM",
                            "file": str(f),
                            "line": line_no,
                            "snippet": (
                                f"`{m_m8.group(0)}` is software-lowered to `FMUL`/`FFMA` by ptxas 13.5 on sm_75+/sm_89 "
                                "(native HMMA.884 only on Volta sm_70) -> use `m16n8k8`/`m16n8k16` (or `// MMA_M8N8K4_OK(reason=...)`)"
                            ),
                        })

                # MATH-01: prmt.b32 sign-replicated byte (0x8880/9991/AAA2/BBB3) + 0x4B400000 magic bias fails arbitrary 24-bit FP32 scales
                if _PRMT_SIGNREP_SEL_RE.search(tpl_str) and not _MAGIC_BIAS_FP16_OK_RE.search(ctx_lines):
                    win_mb = "\n".join(masked_lines[max(0, line_no - 6) : min(len(masked_lines), line_no + 12)])
                    if _MAGIC_BIAS_4B40_RE.search(win_mb):
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "MATH-01_MAGIC_BIAS_FP32_SCALE",
                            "severity": "MEDIUM",
                            "file": str(f),
                            "line": line_no,
                            "snippet": (
                                "Sign-replicated `prmt.b32 0x8880/9991/AAA2/BBB3` + `0x4B400000` corrupts arbitrary 24-bit FP32 scales "
                                "(256/256 errs; loses to `xor_4B00` 1.328x vs 1.679x on sm_89) -> verify FP16-only scale and annotate "
                                "`// MAGIC_BIAS_FP16_OK(reason=...)` or use `xor_4B00`"
                            ),
                        })

                # SYNC-16: PTX %warpid (SR_WARPID) is SM hardware warp slot, not linear_tid >> 5
                if _PTX_WARPID_RE.search(tpl_str) and not _WARPID_OK_RE.search(ctx_lines):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-16_WARPID_INDEXING_HAZARD",
                        "severity": "MEDIUM",
                        "file": str(f),
                        "line": line_no,
                        "snippet": (
                            "PTX `%warpid` (`SR_WARPID`) returns the dynamic SM hardware warp slot, NOT `linear_tid >> 5` "
                            "(never index SMEM/global buffers by `%warpid`; use `(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) >> 5` or `// WARPID_OK(reason=...)`)"
                        ),
                    })

                # SYNC-08: multi-instruction inline PTX writing an output operand before later instructions read inputs without '&' early-clobber
                out_raw = str(asm_node.get("outputs") or "")
                in_raw = str(asm_node.get("inputs") or "")
                if out_raw and in_raw and not _SYNC_ASM_OK_RE.search(ctx_lines):
                    out_constraints = _ASM_OUT_CONSTRAINT_RE.findall(out_raw)
                    in_constraints = _ASM_OUT_CONSTRAINT_RE.findall(in_raw)
                    n_outs = len(out_constraints)
                    n_ins = len(in_constraints)
                    # Split PTX statements cleanly (strip labels/directives)
                    stmts = [
                        st.strip() for st in tpl_str.split(";")
                        if st.strip() and not st.strip().startswith(".") and not st.strip().endswith(":")
                    ]
                    if len(stmts) >= 2 and n_outs > 0 and n_ins > 0:
                        in_indices = set(range(n_outs, n_outs + n_ins))
                        for o_idx, o_con in enumerate(out_constraints):
                            if "&" in o_con or ("=" not in o_con and "+" not in o_con):
                                continue
                            first_write: int | None = None
                            last_in_read: int | None = None
                            for s_i, st in enumerate(stmts):
                                m_dst = _PTX_DST_OPERAND_RE.match(st)
                                if m_dst:
                                    dst_txt = m_dst.group(1) or m_dst.group(2) or ""
                                    dst_ids = {int(x) for x in _PTX_OPERAND_IDX_RE.findall(dst_txt)}
                                    if o_idx in dst_ids and first_write is None:
                                        first_write = s_i
                                    rhs_txt = st[m_dst.end():]
                                    rhs_ids = {int(x) for x in _PTX_OPERAND_IDX_RE.findall(rhs_txt)}
                                    if rhs_ids & in_indices:
                                        last_in_read = s_i
                                else:
                                    all_ids = {int(x) for x in _PTX_OPERAND_IDX_RE.findall(st)}
                                    if all_ids & in_indices:
                                        last_in_read = s_i
                            if first_write is not None and last_in_read is not None and first_write < last_in_read:
                                counts["sync_hazards"] += 1
                                violations.append({
                                    "rule": "SYNC-08_INLINE_PTX_MISSING_EARLY_CLOBBER",
                                    "severity": "HIGH",
                                    "file": str(f),
                                    "line": line_no,
                                    "snippet": (
                                        f"Multi-instruction inline PTX writes `%{o_idx}` (`\"{o_con}\"`) before later read of input operands "
                                        "(silent register-aliasing corruption when inputs alias output -> use fresh `\"=&r\"` early-clobber)"
                                    ),
                                })
                                break

                # SYNC-06 extension: st.release.{gpu,sys} paired with ld.relaxed.{gpu,sys} inside spin loop without acquire fence
                if tu_has_st_release and bool(asm_node.get("in_loop")) and _PTX_LD_RELX_RE.search(tpl_str):
                    win_r = "\n".join(masked_lines[max(0, line_no - 6) : min(len(masked_lines), line_no + 8)])
                    if not re.search(r"ld\.acquire|fence\.acq_rel|__threadfence|cuda::atomic", win_r):
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "SYNC-06_RELAXED_SPIN_POLL",
                            "severity": "MEDIUM",
                            "file": str(f),
                            "line": line_no,
                            "snippet": (
                                "`ld.relaxed.{gpu,sys}` spin-poll paired with `st.release` lacks acquire ordering -> "
                                "use `ld.acquire.gpu` / `ld.acquire.sys` (or post-loop `fence.acq_rel`)"
                            ),
                        })

            # SYNC-09: sm_90+ PDL griddepcontrol.wait inside __global__ with const __restrict__ parameters (ptxas deletes ACQBULK!)
            if _PDL_WAIT_RE.search(tpl_str) and not _SYNC_PDL_OK_RE.search(ctx_lines):
                enclosing_g = next(
                    (g for g in parsed.globals if int(g["line"]) <= line_no <= int(g["end_line"])),
                    None,
                )
                cr_params = list((enclosing_g or {}).get("const_restrict_params") or [])
                if enclosing_g is not None and cr_params:
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-09_PDL_CONST_RESTRICT_ACQBULK_ELISION",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": line_no,
                        "snippet": (
                            f"`{enclosing_g['name']}` uses `griddepcontrol.wait` with `const __restrict__` param(s) "
                            f"`{', '.join(cr_params[:4])}` -> ptxas 13+ emits `LDG.E.CONSTANT` and may hoist/delete `ACQBULK`; "
                            "keep dependent inputs non-const (`T*`) across `griddepcontrol.wait`"
                        ),
                    })

            # SYNC-10: inline PTX `bar.sync id, count` (= barrier.sync.aligned -> deadlocks on divergent entry under sm_70+ ITS!)
            if not is_cpp_api and _PTX_BAR_SYNC_NAMED_RE.search(tpl_str) and not _BAR_SYNC_ALIGNED_OK_RE.search(ctx_lines):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SYNC-10_BAR_SYNC_ALIGNED_HAZARD",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": line_no,
                    "snippet": (
                        "Named `bar.sync id, count` aliases `barrier.sync.aligned` and deadlocks if warp lanes arrive "
                        "from divergent branches -> use unaligned `barrier.sync id, count;` (or `__syncwarp()` before `bar.sync` / `// BAR_SYNC_ALIGNED_OK(reason=...)`)"
                    ),
                })

            # SYNC-05: mbarrier.try_wait / ptx::mbarrier_try_wait[_parity] without retry loop (PTX backward bra OR AST loop)
            if _MBAR_TRY_WAIT_RE.search(tpl_str) and not _SYNC_MBAR_OK_RE.search(ctx_lines):
                has_ptx_loop = False
                if not is_cpp_api:
                    for mlbl in re.finditer(r"([A-Za-z_$%][A-Za-z0-9_$]*)\s*:", tpl_str):
                        lbl = mlbl.group(1)
                        if re.search(rf"\bbra\b[^;]*\b{re.escape(lbl)}\b", tpl_str[mlbl.end():]):
                            has_ptx_loop = True
                            break
                if not has_ptx_loop and not bool(asm_node.get("in_loop")):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": line_no,
                        "snippet": "`mbarrier.try_wait` without retry loop (PTX allows spurious timeout wakeups; wrap in `while` or `@!%p bra` loop)",
                    })

        # SYNC-02: legacy unsynced Volta-deprecated warp ops
        for ml in _LEGACY_WARP_OP_RE.finditer(masked):
            line_no = masked.count("\n", 0, ml.start()) + 1
            op_tok = ml.group(0).rstrip("( \t\n")
            counts["sync_hazards"] += 1
            violations.append({
                "rule": "SYNC-02_LEGACY_UNSYNCED_WARP_OP",
                "severity": "HIGH",
                "file": str(f),
                "line": line_no,
                "snippet": f"Deprecated unsynced warp primitive `{op_tok}()` (UB under sm_70+ ITS -> use `{op_tok}_sync(mask, ...)`)",
            })

        # SYNC-03: `__activemask()` passed directly into warp collective / `__syncwarp`
        for ma in _ACTIVEMASK_COLLECTIVE_RE.finditer(masked):
            line_no = masked.count("\n", 0, ma.start()) + 1
            ctx_a = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
            if _SYNC_MASK_OK_RE.search(ctx_a):
                continue
            counts["sync_hazards"] += 1
            violations.append({
                "rule": "SYNC-03_ACTIVEMASK_IN_COLLECTIVE",
                "severity": "HIGH",
                "file": str(f),
                "line": line_no,
                "snippet": (
                    f"`__activemask()` used directly as collective mask (`{ma.group(0)[:60]}`) -> "
                    "ITS mask divergence hazard; pass explicit mask (`0xFFFFFFFFu` or full-warp `__ballot_sync`)"
                ),
            })

        # SYNC-06: volatile spin-wait loop without atomic/acquire-release fence (advisory MEDIUM)
        vol_vars: list[tuple[str, int]] = []
        for mv in _VOLATILE_VAR_DECL_RE.finditer(masked):
            vol_vars.append((mv.group(1), masked.count("\n", 0, mv.start()) + 1))
        for idx_ln, ln in enumerate(masked_lines, 1):
            if not re.search(r"\bwhile\s*\(", ln):
                continue
            has_inline_vol = bool(re.search(r"\bwhile\s*\([^)]*\bvolatile\b", ln))
            matched_vvar = next(
                (vn for vn, vl in vol_vars if vl <= idx_ln <= vl + 40 and re.search(rf"\b{re.escape(vn)}\b", ln)),
                None,
            )
            if has_inline_vol or matched_vvar:
                win = "\n".join(masked_lines[max(0, idx_ln - 5) : min(len(masked_lines), idx_ln + 7)])
                if not re.search(r"atomic_ref|atomicAdd|atomicCAS|ld\.acquire|ld\.relaxed|__threadfence|cuda::atomic", win):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-06_VOLATILE_FLAG_SPIN",
                        "severity": "MEDIUM",
                        "file": str(f),
                        "line": idx_ln,
                        "snippet": (
                            "`volatile` spin-wait lacks hardware/compiler ordering -> "
                            "use `cuda::atomic_ref` (`memory_order_relaxed` poll + post-loop `memory_order_acquire` fence)"
                        ),
                    })

        # SYNC-11: lane-varying subgroup mask (`0xFu << (lane & ~3)`) in `__shfl_*_sync` without converged `__activemask() == 0xffffffffu` fast-path
        sg_mask_vars: list[tuple[str, int]] = [
            (m.group(1), masked.count("\n", 0, m.start()) + 1)
            for m in _SUBGROUP_MASK_SHIFT_DECL_RE.finditer(masked)
        ]
        shfl_sg_hits: list[int] = [masked.count("\n", 0, m.start()) + 1 for m in _SHFL_INLINE_LANE_MASK_RE.finditer(masked)]
        for vname, vline in sg_mask_vars:
            v_re = re.compile(rf"\b__shfl(?:_xor|_down|_up)?_sync\s*\(\s*{re.escape(vname)}\b")
            for m in v_re.finditer(masked):
                ln_no = masked.count("\n", 0, m.start()) + 1
                if vline <= ln_no <= vline + 30:
                    shfl_sg_hits.append(ln_no)
        for ln_no in sorted(set(shfl_sg_hits)):
            win_s = "\n".join(orig_lines[max(0, ln_no - 8) : min(len(orig_lines), ln_no + 3)])
            if _SUBGROUP_MASK_OK_RE.search(win_s):
                continue
            if re.search(r"__activemask\s*\(\s*\)\s*==\s*0x[fF]{8}[uU]?", win_s):
                continue
            counts["sync_hazards"] += 1
            violations.append({
                "rule": "SYNC-11_NONUNIFORM_SUBGROUP_SHFL_MASK",
                "severity": "MEDIUM",
                "file": str(f),
                "line": ln_no,
                "snippet": (
                    "Lane-varying subgroup mask in `__shfl_*_sync` defeats uniform-mask fast path and forces `WARPSYNC` "
                    "serialization -> guard full warps with `if (__activemask() == 0xffffffffu)` -> `0xffffffffu` (or `// SUBGROUP_MASK_OK(reason=...)`)"
                ),
            })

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

        # SYNC-12: sub-warp full-mask max reduction reading shared memory without -INFINITY identity guard
        for g in parsed.globals:
            g_start = max(0, int(g["line"]) - 1)
            g_end = min(len(masked_lines), int(g["end_line"]))
            g_body = "\n".join(masked_lines[g_start:g_end])
            sm_names = {ms.group(1) for ms in _SHARED_ARR_NAME_RE.finditer(g_body)}
            if not sm_names:
                continue
            for mm in _SHFL_DOWN_MAX_RE.finditer(g_body):
                vname = mm.group(1)
                init_re = re.compile(rf"\b{re.escape(vname)}\s*=\s*([^;\n]+);")
                m_init = init_re.search(g_body[: mm.start()])
                if not m_init:
                    continue
                rhs = m_init.group(1)
                if not any(re.search(rf"\b{re.escape(sn)}\s*\[", rhs) for sn in sm_names):
                    continue
                if "?" in rhs or re.search(r"INFINITY|FLT_MAX|1e3|3\.4e|HUGE_VAL", rhs, re.IGNORECASE):
                    continue
                ln_no = g_start + g_body[: mm.start()].count("\n") + 1
                ctx_sw = "\n".join(orig_lines[max(0, ln_no - 6) : min(len(orig_lines), ln_no + 2)])
                if _SUBWARP_MAX_OK_RE.search(ctx_sw):
                    continue
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SYNC-12_SUBWARP_MAX_ZERO_INIT",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": ln_no,
                    "snippet": (
                        f"Sub-warp `fmaxf({vname}, __shfl_down_sync(0xffffffffu, ...))` loads `{rhs.strip()[:48]}` "
                        "without `-INFINITY` identity guard (returns 0.0 on all-negative logits; use `(lane < n_warps) ? sm[lane] : -INFINITY`)"
                    ),
                })

        # SYNC-14: __shfl_{up,down}_sync with literal delta >= width (hardware masks delta by 31, NOT width - 1)
        for m_sd in _SHFL_UP_DOWN_LIT_RE.finditer(masked):
            op_s = m_sd.group(1)
            delta_v = int(m_sd.group(2), 0)
            width_v = int(m_sd.group(3), 0)
            if width_v in (2, 4, 8, 16, 32) and (delta_v & 31) >= width_v:
                line_no = masked.count("\n", 0, m_sd.start()) + 1
                ctx_sd = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
                if not _SYNC_MASK_OK_RE.search(ctx_sd):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-14_SHFL_DELTA_GE_WIDTH",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": line_no,
                        "snippet": (
                            f"`{op_s}(..., delta={delta_v}, width={width_v})` has `delta & 31 >= width`: hardware masks `delta` by `31`, "
                            "NOT `width - 1` (silently clamps every lane to self with `p=0`)"
                        ),
                    })

        # SYNC-15: __shfl_xor_sync with partial literal mask != 0xFFFFFFFF (SHFL.BFLY returns 0 with p=1 for inactive src <= maxLane)
        for m_sx in _SHFL_XOR_LIT_MASK_RE.finditer(masked):
            mask_v = int(m_sx.group(1), 0)
            if (mask_v & 0xFFFFFFFF) != 0xFFFFFFFF:
                line_no = masked.count("\n", 0, m_sx.start()) + 1
                ctx_sx = "\n".join(orig_lines[max(0, line_no - 4) : min(len(orig_lines), line_no + 1)])
                if not _SYNC_MASK_OK_RE.search(ctx_sx) and not _SUBGROUP_MASK_OK_RE.search(ctx_sx):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-15_SHFL_XOR_PARTIAL_MASK_ZERO_TRAP",
                        "severity": "MEDIUM",
                        "file": str(f),
                        "line": line_no,
                        "snippet": (
                            f"`__shfl_xor_sync({m_sx.group(1)}, ...)` uses partial mask: on sm_89 `SHFL.BFLY`, when `src <= maxLane` "
                            "is inactive in `mask`, hardware sets `p=1` and returns `0` (not self) -> use `0xFFFFFFFFu` or `// SYNC_MASK_OK(reason=...)`"
                        ),
                    })

        # SYNC-17: __match_{any,all}_sync on float/double (compares raw bits: +0 != -0, distinct NaN payloads diverge)
        float_vars: list[tuple[str, int]] = [
            (mf.group(1), masked.count("\n", 0, mf.start()) + 1)
            for mf in _FLOAT_VAR_DECL_RE.finditer(masked)
            if mf.group(1)
        ]
        for m_mt in _MATCH_SYNC_CALL_RE.finditer(masked):
            op_mt = m_mt.group(1)
            val_expr = m_mt.group(2).strip()
            line_no = masked.count("\n", 0, m_mt.start()) + 1
            is_fp_expr = bool(_FLOAT_CAST_OR_LIT_RE.search(val_expr))
            if not is_fp_expr:
                ident_m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)", val_expr)
                if ident_m:
                    vnm = ident_m.group(1)
                    is_fp_expr = any(fn == vnm and fl <= line_no <= fl + 60 for fn, fl in float_vars)
            if is_fp_expr:
                ctx_mt = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
                if not _MATCH_BITWISE_OK_RE.search(ctx_mt):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-17_MATCH_SYNC_FLOAT_BITWISE",
                        "severity": "MEDIUM",
                        "file": str(f),
                        "line": line_no,
                        "snippet": (
                            f"`{op_mt}(..., {val_expr[:40]})` compares floating-point values bitwise (`+0.0 != -0.0`, distinct NaN payloads diverge) -> "
                            "canonicalize or compare integer keys (or `// MATCH_BITWISE_OK(reason=...)`)"
                        ),
                    })

        # SYNC-07: per-TU grid.sync() check (never silenced by unrelated cooperative launch in another file)
        if not tu_has_coop_launch:
            grid_vars = {"grid"}
            for mgv in _GRID_GROUP_VAR_RE.finditer(masked):
                vnm = mgv.group(1) or mgv.group(2)
                if vnm:
                    grid_vars.add(vnm)
            grid_sync_re = re.compile(
                r"\b(?:this_grid\s*\(\s*\)\s*\.sync|cooperative_groups::sync|(?:"
                + "|".join(re.escape(v) for v in sorted(grid_vars))
                + r")\s*\.\s*sync)\s*\("
            )
            for mg in grid_sync_re.finditer(masked):
                line_no = masked.count("\n", 0, mg.start()) + 1
                ctx_g = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
                if not _COOP_LAUNCH_OK_RE.search(ctx_g):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK",
                        "severity": "MEDIUM",
                        "file": str(f),
                        "line": line_no,
                        "snippet": (
                            f"`{mg.group(0).strip()}` found without `cudaLaunchCooperativeKernel` in `{f.name}` "
                            "(deadlocks on oversubscribed grid; verify co-residency or annotate `// COOP_LAUNCH_OK(reason=...)`)"
                        ),
                    })


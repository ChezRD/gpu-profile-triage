"""Inline PTX, barrier, mbarrier, PDL, MMA, and MATH-01 CUDA hygiene scanner."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .sync_patterns import (
    _ASM_OUT_CONSTRAINT_RE,
    _BAR_SYNC_ALIGNED_OK_RE,
    _MAGIC_BIAS_4B40_RE,
    _MAGIC_BIAS_FP16_OK_RE,
    _MBAR_TRY_WAIT_RE,
    _MMA_M8N8K4_OK_RE,
    _MMA_SP_OK_RE,
    _PDL_WAIT_RE,
    _PRMT_SIGNREP_SEL_RE,
    _PTX_ATOM_SHARED_SYS_RE,
    _PTX_BAR_SYNC_NAMED_RE,
    _PTX_COMMENT_RE,
    _PTX_DST_OPERAND_RE,
    _PTX_LD_RELX_RE,
    _PTX_MMA_M8N8K4_SW_RE,
    _PTX_MMA_SP_K32_F16_PSEL_RE,
    _PTX_MMA_SP_LONG_PSEL_RE,
    _PTX_NAMED_BAR_LIT_RE,
    _PTX_OPERAND_IDX_RE,
    _PTX_ST_REL_RE,
    _PTX_SYNC_INSN_RE,
    _PTX_WARPID_RE,
    _SYNC_ASM_OK_RE,
    _SYNC_MBAR_OK_RE,
    _SYNC_PDL_OK_RE,
    _WARPID_OK_RE,
)


def _scan_ptx_and_mma_file(
    f: Path,
    orig_lines: list[str],
    parsed: Any,
    masked: str,
    masked_lines: list[str],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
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


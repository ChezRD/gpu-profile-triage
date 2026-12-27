"""SASS pipe-cycle, 64-bit address live-out, MUFU offload, and byte-wide SMEM auditor."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .common import run_cmd
from .docker_tool import run_cuobjdump


_SASS_INST_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(?:\{\s*)?(@!?U?P(?:T|\d+)\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")
_ARCH_HDR_RE = re.compile(r"code\s+for\s+(sm_\w+)", re.I)
_SASS_REG_RE = re.compile(r"\b(U?R\d+)\b")
_SASS_MEM_ADDR64_RE = re.compile(r"\[(U?R\d+)\.64\b")
_SASS_HEX_TGT_RE = re.compile(r"\b0x([0-9a-fA-F]+)\b")
_SASS_MEM64_OPS = frozenset({"LDG", "STG", "LDGSTS", "ATOMG", "ATOM", "RED", "PRFETCH", "CCTL", "LD", "ST"})
_SASS_ADDR_PROP_OPS = frozenset({
    "IMAD", "IADD3", "IADD", "LEA", "SHF", "SHL", "SHR", "LOP3", "MOV", "SEL", "R2UR",
    "ULDC", "UIMAD", "UIADD3", "ULEA", "USHF", "USHL", "USHR", "ULOP3", "UMOV",
})
_SASS_NO_DST_MEM_OPS = frozenset({"STG", "ST", "RED", "PRFETCH", "CCTL", "LDGSTS", "STS", "STL"})
_SASS_FFMA_BASES = {"FFMA", "FMUL", "FADD"}
_SASS_FP_ALU_BASES = {"FMNMX", "FSETP", "FSEL"}
_SASS_INT32_BASES = {"IADD3", "IMAD", "LOP3", "PRMT", "SHF", "SHL", "SHR", "BFE", "BFI", "ISETP", "ISEL", "POPC", "LEA", "FLO", "IMNMX"}
_SASS_CONV_BASES = {"I2FP", "F2IP", "F2FP", "I2F", "F2I", "F2F"}
_SASS_TC_INT_BASES = {"IMMA", "BMMA", "IDP", "IDP4A", "IGMMA", "BGMMA"}
_SASS_FP16_64_BASES = {"HFMA2", "HMUL2", "HADD2", "HMMA", "HGMMA", "DFMA", "DMUL", "DADD", "DMMA"}
# Archs with 1:1 FP32:INT32 pipe throughput (64 FP32/SM -> 2.0 cyc/warp vs 1.0 cyc/warp on 128-FP32 sm_86/89/90/100/120)
_TWO_CYC_FFMA_ARCHS = frozenset({"sm_70", "sm_75", "sm_80"})


def _sass_reg_span(r0: str, count: int) -> set[str]:
    if r0.startswith("UR"):
        n = int(r0[2:])
        return {f"UR{n + k}" for k in range(count)}
    if r0.startswith("R"):
        n = int(r0[1:])
        return {f"R{n + k}" for k in range(count)}
    return {r0}


def _sass_dst_width(op_full: str, base: str) -> int:
    if ".128" in op_full or ".M88.4" in op_full or ".MT88.4" in op_full:
        return 4
    if ".WIDE" in op_full or ".64" in op_full or ".M88.2" in op_full or ".MT88.2" in op_full:
        return 2
    if base in ("IMMA", "HMMA", "BMMA", "QMMA"):
        return 4
    return 1


def _sass_parse_def_uses(op_full: str, base: str, ops_str: str) -> tuple[set[str], set[str], set[str]]:
    """Extract (dst_regs, addr64_regs, src_regs) from one SASS instruction."""
    addr_regs: set[str] = set()
    for m in _SASS_MEM_ADDR64_RE.finditer(ops_str):
        addr_regs |= _sass_reg_span(m.group(1), 2)
    parts = [p.strip() for p in ops_str.split(",") if p.strip()]
    dst_regs: set[str] = set()
    src_regs: set[str] = set()
    if base in _SASS_NO_DST_MEM_OPS:
        for p in parts:
            if "[" not in p:
                src_regs.update(_SASS_REG_RE.findall(p))
            else:
                # Include index/offset regs inside `[UR4.64+R6]` as address-feeding uses
                addr_regs.update(_SASS_REG_RE.findall(p))
    elif parts:
        d = _SASS_REG_RE.findall(parts[0])
        if d and "[" not in parts[0]:
            dst_regs |= _sass_reg_span(d[0], _sass_dst_width(op_full, base))
            start_i = 1
        else:
            start_i = 0
        for p in parts[start_i:]:
            if "[" not in p:
                src_regs.update(_SASS_REG_RE.findall(p))
            else:
                addr_regs.update(_SASS_REG_RE.findall(p))
    return dst_regs, addr_regs, src_regs


def _sass_compute_addr64_live_out(
    parsed_insts: list[tuple[int, str, str, str, list[str], str, set[str], set[str], set[str]]],
) -> list[set[str]]:
    """CFG backward liveness for registers that feed 64-bit global memory `[R*.64]` addresses.

    Follows loop back-edges via `BRA 0x<pc>` targets and stops at unconditional `EXIT`/`RET`,
    distinguishing 64-bit pointer offset chains (`IMAD.WIDE` + `LEA`/`LEA.HI.X`/`IADD3`/`IMAD.X`
    -> `[R*.64]` in `LDG`/`STG`/`LDGSTS`/`ATOMG`/`RED`) from scalar 64-bit arithmetic (`int64_t`
    Q31 scaling, `int64_t` accumulators, `/3` magic multiplies).
    """
    n = len(parsed_insts)
    if n == 0:
        return []
    pc_to_idx = {inst[0]: i for i, inst in enumerate(parsed_insts)}
    succs: list[list[int]] = [[] for _ in range(n)]
    for i, (_pc, pred, _op_full, base, _parts_op, ops_str, _dsts, _addrs, _srcs) in enumerate(parsed_insts):
        if base in ("EXIT", "RET") and not pred:
            continue
        if base == "BRA":
            tm = _SASS_HEX_TGT_RE.search(ops_str)
            if tm:
                tpc = int(tm.group(1), 16)
                if tpc in pc_to_idx:
                    succs[i].append(pc_to_idx[tpc])
            if pred and i + 1 < n:
                succs[i].append(i + 1)
        elif i + 1 < n:
            succs[i].append(i + 1)

    live_in: list[set[str]] = [set() for _ in range(n)]
    live_out: list[set[str]] = [set() for _ in range(n)]
    for _ in range(24):
        changed = False
        for i in range(n - 1, -1, -1):
            out_s: set[str] = set()
            for s in succs[i]:
                out_s |= live_in[s]
            _pc, pred, _op_full, base, _parts_op, _ops_str, dsts, addrs, srcs = parsed_insts[i]
            in_s = set(out_s)
            hit = bool(dsts & out_s)
            if not pred:
                in_s -= dsts
            if hit and base in _SASS_ADDR_PROP_OPS:
                in_s |= srcs
            if base in _SASS_MEM64_OPS:
                in_s |= addrs
            if in_s != live_in[i] or out_s != live_out[i]:
                live_in[i] = in_s
                live_out[i] = out_s
                changed = True
        if not changed:
            break
    return live_out


_DIV_LDC_OP_RE = re.compile(r"c\[[^\]]+\]\[\s*(?:[^\]]*\+\s*)?R\d+\b")
_REG_NUM_RE = re.compile(r"^R(\d+)(?:\.[A-Za-z0-9_]+)*$")


def _audit_sass_pipe_cycles(binary_path: Path, cuobj: str | None = None) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Count per-kernel SASS pipe ops, MUFU sub-opcodes, scalar F2I/I2F, byte-wide SMEM, divergent LDC c[bank][R*], and half-zeroed IMMA.16832."""
    if cuobj:
        res = run_cmd([cuobj, "-sass", str(binary_path)], timeout=120)
    else:
        res = run_cuobjdump(binary_path, ["-sass"])
    if res.returncode != 0:
        raise RuntimeError(f"cuobjdump -sass failed on `{binary_path}` (rc={res.returncode}): {(res.stderr or res.stdout or '').strip()[:240]}")
    rows: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    mufu_warnings: list[dict[str, Any]] = []
    smem_bw_warnings: list[dict[str, Any]] = []
    div_ldc_warnings: list[dict[str, Any]] = []
    half_zero_imma_warnings: list[dict[str, Any]] = []
    raw_sass = res.stdout or ""
    arch_marks = [(m.start(), m.group(1).lower()) for m in _ARCH_HDR_RE.finditer(raw_sass)]
    fn_matches = list(re.finditer(r"Function\s*:\s*", raw_sass))
    for fn_i, fm in enumerate(fn_matches):
        blk_start = fm.end()
        blk_end = fn_matches[fn_i + 1].start() if fn_i + 1 < len(fn_matches) else len(raw_sass)
        block = raw_sass[blk_start:blk_end]
        block_arch = ""
        for pos, a_name in arch_marks:
            if pos < fm.start():
                block_arch = a_name
            else:
                break
        lines = block.splitlines()
        if not lines:
            continue
        sym = lines[0].strip()
        tot = ffma = fp_alu = int32 = imad_arith_wh = imad_ptr = conv_packed = scalar_f2i_i2f = mufu = tc_int = fp16_64 = bars = 0
        lds_byte = sts_byte = div_ldc = half_zero_imma_k32 = 0
        mufu_sub: dict[str, int] = {"RCP": 0, "RSQ": 0, "EX2": 0, "LG2": 0, "TANH": 0, "TRIG": 0}
        parsed_insts: list[tuple[int, str, str, str, list[str], str, set[str], set[str], set[str]]] = []
        has_imad_wide_or_x = False
        for ln in lines[1:]:
            m = _SASS_INST_RE.search(ln)
            if not m:
                continue
            pc = int(m.group(1), 16)
            pred = (m.group(2) or "").strip()
            op_full = m.group(3)
            operands = m.group(4)
            parts_op = op_full.split(".")
            base = parts_op[0]
            if base == "IMAD" and (".WIDE" in op_full or ".X" in op_full):
                has_imad_wide_or_x = True
            dsts, addrs, srcs = _sass_parse_def_uses(op_full, base, operands)
            parsed_insts.append((pc, pred, op_full, base, parts_op, operands, dsts, addrs, srcs))
        if not parsed_insts:
            continue
        addr_live_out = _sass_compute_addr64_live_out(parsed_insts) if has_imad_wide_or_x else []
        zero_regs: set[str] = set()
        for idx, (_pc, _pred, op_full, base, parts_op, operands, dsts, _addrs, _srcs) in enumerate(parsed_insts):
            tot += 1
            if base in ("BRA", "CALL", "RET", "EXIT", "BRX", "BSSY", "BSYNC"):
                zero_regs.clear()
            if base == "LDC" and _DIV_LDC_OP_RE.search(operands):
                div_ldc += 1
            if base == "IMMA" and ("16832" in op_full or "8832" in op_full):
                im_parts = [p.strip() for p in operands.split(",")]
                if len(im_parts) >= 3:
                    ma = _REG_NUM_RE.match(im_parts[1])
                    mb = _REG_NUM_RE.match(im_parts[2])
                    is_hz = False
                    if mb:
                        b0 = int(mb.group(1))
                        if f"R{b0}" in zero_regs or f"R{b0 + 1}" in zero_regs:
                            is_hz = True
                    if not is_hz and ma:
                        a0 = int(ma.group(1))
                        if (f"R{a0}" in zero_regs and f"R{a0 + 1}" in zero_regs) or (
                            f"R{a0 + 2}" in zero_regs and f"R{a0 + 3}" in zero_regs
                        ):
                            is_hz = True
                    if is_hz:
                        half_zero_imma_k32 += 1
            # Track per-BB constant-zero GPRs (`MOV Rk, RZ` / `MOV Rk, 0x0` / `IMAD.MOV* Rk, RZ, RZ, RZ`)
            if dsts:
                op_parts = [p.strip() for p in operands.split(",")]
                is_zero_def = (
                    (base == "MOV" and len(op_parts) >= 2 and op_parts[1] in ("RZ", "0x0", "0"))
                    or (base == "IMAD" and ".MOV" in op_full and len(op_parts) >= 4 and op_parts[3] in ("RZ", "0x0", "0"))
                )
                if is_zero_def and not _pred:
                    zero_regs.update(dsts)
                else:
                    zero_regs.difference_update(dsts)
            if base == "LDS" and any(tok in ("U8", "S8", "8") for tok in parts_op[1:]):
                lds_byte += 1
            elif base == "STS" and any(tok in ("U8", "S8", "8") for tok in parts_op[1:]):
                sts_byte += 1
            if base == "IMAD" and ".HI" in op_full:
                imad_arith_wh += 1
            elif base == "IMAD" and ".WIDE" in op_full:
                parts = [p.strip() for p in operands.split(",")]
                feeds_ptr64 = bool(dsts & addr_live_out[idx]) if addr_live_out else False
                if (len(parts) >= 4 and parts[-1].startswith("c[")) or feeds_ptr64:
                    imad_ptr += 1
                else:
                    imad_arith_wh += 1
            elif base == "IMAD" and ".X" in op_full:
                parts = [p.strip() for p in operands.split(",")]
                feeds_ptr64 = bool(dsts & addr_live_out[idx]) if addr_live_out else False
                is_trivial_carry = len(parts) >= 3 and (parts[1] == "RZ" or parts[2] in ("RZ", "0x1", "1"))
                if feeds_ptr64:
                    imad_ptr += 1
                elif is_trivial_carry:
                    int32 += 1
                else:
                    imad_arith_wh += 1
            elif base in _SASS_FFMA_BASES:
                ffma += 1
            elif base in _SASS_FP_ALU_BASES:
                fp_alu += 1
            elif base in _SASS_INT32_BASES:
                int32 += 1
            elif base in _SASS_CONV_BASES:
                if base in ("F2I", "I2F", "F2F"):
                    scalar_f2i_i2f += 1
                else:
                    conv_packed += 1
            elif base == "MUFU":
                mufu += 1
                sub = parts_op[1] if len(parts_op) > 1 else ""
                if sub in ("RCP", "RSQ", "EX2", "LG2", "TANH"):
                    mufu_sub[sub] += 1
                elif sub in ("SIN", "COS"):
                    mufu_sub["TRIG"] += 1
            elif base in _SASS_TC_INT_BASES:
                tc_int += 1
            elif base in _SASS_FP16_64_BASES:
                fp16_64 += 1
            elif base == "BAR" and ".SYNC" in op_full:
                bars += 1
        if tot == 0:
            continue
        conv = conv_packed + scalar_f2i_i2f
        ffma_w = 2.0 if block_arch in _TWO_CYC_FFMA_ARCHS else 1.0
        ffma_cyc = ffma_w * ffma
        int32_cyc = 2.0 * (int32 + fp_alu)
        imad_wh_cyc = 4.0 * imad_arith_wh
        imad_ptr_cyc = 4.0 * imad_ptr
        conv_cyc = 2.0 * conv_packed + 8.0 * scalar_f2i_i2f
        mufu_cyc = 8.0 * mufu
        est_arith_cyc = ffma_cyc + int32_cyc + imad_wh_cyc + conv_cyc + mufu_cyc
        est_cyc = est_arith_cyc + imad_ptr_cyc
        wh_share = round(100.0 * imad_wh_cyc / est_arith_cyc, 1) if est_arith_cyc > 0 else 0.0
        mufu_share = round(100.0 * mufu_cyc / est_arith_cyc, 1) if est_arith_cyc > 0 else 0.0
        rec = {
            "symbol": sym,
            **({"arch": block_arch} if block_arch else {}),
            "total_insts": tot,
            "ffma_ops": ffma,
            "fp_alu_ops": fp_alu,
            "int32_ops": int32,
            "imad_wide_hi_ops": imad_arith_wh,
            "imad_ptr_ops": imad_ptr,
            "conv_ops": conv,
            "scalar_f2i_i2f_ops": scalar_f2i_i2f,
            "lds_byte_ops": lds_byte,
            "sts_byte_ops": sts_byte,
            "divergent_ldc_ops": div_ldc,
            "half_zero_imma_k32_ops": half_zero_imma_k32,
            "mufu_ops": mufu,
            "mufu_breakdown": {k: v for k, v in mufu_sub.items() if v > 0},
            "mufu_share_pct": mufu_share,
            "tc_int_ops": tc_int,
            "fp16_64_ops": fp16_64,
            "bar_sync_ops": bars,
            "imad_wide_hi_cycles": round(imad_wh_cyc, 1),
            "est_arith_cycles": round(est_arith_cyc, 1),
            "est_pipe_cycles": round(est_cyc, 1),
            "imad_wide_hi_share_pct": wh_share,
        }
        rows.append(rec)
        if div_ldc > 0:
            div_ldc_warnings.append({
                "symbol": sym,
                "divergent_ldc_ops": div_ldc,
                "advice": (
                    "Divergent constant-cache `LDC c[bank][R*]` serializes across warp lanes (5.7x-11.0x slower on sm_89 even for 16B LUTs). "
                    "Replace <=16-entry LUTs with 4-word `table16` `__byte_perm` (`PRMT`) register LUT (`0` LDC/SMEM) or 64..256-entry LUTs with `__shared__ int32_t lut[256]`."
                ),
            })
        if half_zero_imma_k32 > 0:
            half_zero_imma_warnings.append({
                "symbol": sym,
                "half_zero_imma_k32_ops": half_zero_imma_k32,
                "advice": (
                    "Half-zeroed `IMMA.16832` (zeroing upper/lower K=16 half via `RZ`) wastes 2.30x TC cycles and +8 regs vs native `mma.sync.aligned.m16n8k16`. "
                    "Use native `m16n8k16` for `scale_stride == 16` formats (`Q6_K`, `NVFP4`, `IQ1_M`)."
                ),
            })
        if lds_byte > 0 or sts_byte > 0:
            smem_bw_warnings.append({
                "symbol": sym,
                "lds_byte_ops": lds_byte,
                "sts_byte_ops": sts_byte,
                "advice": (
                    "Byte-wide SMEM `LDS.S8`/`LDS.U8`/`STS.U8` cuts SMEM BW 4x and triggers bank conflicts on sub-word strides (BAN-11). "
                    "Pack 4x int8 into `uint32_t` (`LDS.32` + `PRMT`/`__dp4a`) or 16x int8 into `uint4`/`LDSM.x4` (`LDS.128`) with XOR swizzle (`swizzle_64b_xor`/`swizzle_128b_xor`) or `+4B`/`+16B` pad."
                ),
            })
        if (imad_arith_wh >= 3 and wh_share >= 10.0) or (imad_arith_wh >= 25 and wh_share >= 5.0):
            warnings.append({
                "symbol": sym,
                "imad_wide_hi_ops": imad_arith_wh,
                "imad_wide_hi_cycles": round(imad_wh_cyc, 1),
                "ffma_ops": ffma,
                "imad_wide_hi_share_pct": wh_share,
                "advice": (
                    "Arithmetic IMAD.WIDE/IMAD.HI costs 4.0 cyc/warp (half-rate INT pipe + reg-pair pressure) vs 1.0 cyc/warp for native FFMA on sm_86/sm_89/sm_120. "
                    "Keep global/SMEM buffers & IMMA/dp4a loops Pure-INT, replace constant `/3` with `(x*171)>>9` (32-bit IMAD+SHF), "
                    "and keep 1D in-register scalar scaling in native FFMA unless Δcycles = 1.0*ΔFFMA + 2.0*ΔINT32 + 4.0*ΔIMAD.WIDE/HI + 8.0*ΔI2F/F2I < 0."
                ),
            })
        is_ex2_rcp_pair = mufu_sub["EX2"] > 0 and mufu_sub["RCP"] > 0
        non_tanh_mufu = mufu_sub["EX2"] + mufu_sub["RCP"] + mufu_sub["RSQ"]
        offloadable_mufu = non_tanh_mufu + mufu_sub["LG2"] + mufu_sub["TRIG"]
        offloadable_mufu_share = round(100.0 * (8.0 * offloadable_mufu) / est_arith_cyc, 1) if est_arith_cyc > 0 else 0.0
        # Pure `MUFU.TANH`-only (0 EX2/RCP/RSQ/LG2/TRIG and 0 scalar F2I/I2F) is ALREADY the target
        # single-instruction `tanh.approx.f32` activation path; only flag offloadable SFU ops or VQ_MUFU clashes.
        if is_ex2_rcp_pair or (offloadable_mufu >= 4 and offloadable_mufu_share >= 15.0) or (mufu >= 2 and scalar_f2i_i2f > 0):
            is_high_mufu = (
                is_ex2_rcp_pair
                or non_tanh_mufu >= 8
                or (offloadable_mufu >= 8 and offloadable_mufu_share >= 15.0)
                or (mufu >= 4 and scalar_f2i_i2f >= 32)
            )
            hints: list[str] = []
            if is_ex2_rcp_pair:
                hints.append("SiLU/sigmoid EX2+RCP -> single tanh.approx.f32 (+86.8% on sm_89)")
            if mufu_sub["RCP"] > 0:
                hints.append("MUFU.RCP -> 0x7EF311C2u - __float_as_uint(x) + 2/3 NR FFMA (50/50 split: +46.7% on sm_89)")
            if mufu_sub["RSQ"] > 0:
                hints.append("MUFU.RSQ (ILP>=4) -> 0x5F375A86u - (u>>1) + 2 NR FFMA (75/25 split: +23.1% on sm_89)")
            if mufu_sub["EX2"] > 0:
                hints.append("MUFU.EX2 -> Cody-Waite 0x4B400000 Horner-3 FFMA (50/50 split: +46.3%, 0 F2I)")
            if scalar_f2i_i2f > 0:
                hints.append(f"{scalar_f2i_i2f}x scalar F2I/I2F collides with MUFU on VQ_MUFU -> use F2IP/I2FP or magic-bias FADD 12582912.0f")
            if not hints:
                hints.append("Check SFU/MUFU density (8 cyc/warp on mio_pipe); offload saturated RCP/RSQ/EX2 to FFMA (1 cyc/warp).")
            mufu_warnings.append({
                "symbol": sym,
                "severity": "HIGH" if is_high_mufu else "MEDIUM",
                "mufu_ops": mufu,
                "mufu_cycles": round(mufu_cyc, 1),
                "mufu_share_pct": mufu_share,
                "mufu_breakdown": {k: v for k, v in mufu_sub.items() if v > 0},
                "scalar_f2i_i2f_ops": scalar_f2i_i2f,
                "advice": "; ".join(hints),
            })
    rows.sort(key=lambda r: (-r["imad_wide_hi_cycles"], -r["est_pipe_cycles"]))
    warnings.sort(key=lambda w: -w["imad_wide_hi_cycles"])
    mufu_warnings.sort(key=lambda w: (0 if w.get("severity") == "HIGH" else 1, -w["mufu_cycles"], -w["scalar_f2i_i2f_ops"]))
    smem_bw_warnings.sort(key=lambda w: -(w["lds_byte_ops"] + w["sts_byte_ops"]))
    div_ldc_warnings.sort(key=lambda w: -w["divergent_ldc_ops"])
    half_zero_imma_warnings.sort(key=lambda w: -w["half_zero_imma_k32_ops"])
    return rows, warnings, mufu_warnings, smem_bw_warnings, div_ldc_warnings, half_zero_imma_warnings



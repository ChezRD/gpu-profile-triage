"""Offline SASS hot-loop pipe audit and analytical roofline predictor for all 9 CUDA rungs."""
from __future__ import annotations

import re
import statistics
import subprocess
from pathlib import Path
from typing import Any

from .codegen_regime_basis import RUNG_CAPABILITY_DAG
from .config_loader import load_hw_pipe_model_cfg
from .env_check import find_nvidia_bin_optional
from .ptxas_tool_parts.elf_and_sass import _DOT_EDGE_RE, _DOT_SUBGRAPH_RE

_HW_CFG = load_hw_pipe_model_cfg()
_OP_W = _HW_CFG["opcode_weights"]
_RL_CFG = _HW_CFG["roofline_model"]
_PG_THR = _HW_CFG["perf_gate_thresholds"]
_PIPES_CFG = _HW_CFG["pipes"]

_TC_OP_RE = re.compile(
    r"\b(?:HMMA|IMMA|BMMA|QMMA|GMMA|IGMMA|HGMMA|WGMMA|UTCMMA|UTCIMMA|UTCOMMA|OMMA)(?:\.\w+)*\b"
)
_DP4A_OP_RE = re.compile(r"\bIDP(?:\.\w+)*\b")
_MEM64_OP_RE = re.compile(r"\b(?:LDG|STG|LDGSTS|ATOMG|ATOM|RED|UTMALDG|UBLKCP|TMA)(?:\.\w+)*\b")
_LDG_ANY_RE = re.compile(r"\b(?:LDG|LDGSTS|UTMALDG|UBLKCP)(?:\.\w+)*\b")
_LDG_EF_RE = re.compile(r"\bLDG\.E(?:\.\w+)*\.EF\b")
_REG_RE = re.compile(r"\bR(\d+)\b")
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_MEM_VEC_RE = re.compile(
    r"\b(?:LDGSTS|UTMALDG|UBLKCP(?:\.\w+)*|LDG\.E(?:\.\w+)*\.(?:128|64|256)|LDS(?:\.\w+)*\.128|LDSM(?:\.\w+)*|STG\.E(?:\.\w+)*\.128)\b"
)
_BYTE_WIDE_RE = re.compile(
    r"\b(?:LDG\.E(?:\.\w+)*\.[US]8|LDS(?:\.\w+)*\.[US]8|STS(?:\.\w+)*\.[US]8)\b"
)
_IMAD_WIDE_HI_RE = re.compile(r"\bIMAD\.(?:WIDE|HI)(?:\.\w+)*\b")
_IMAD_LO_RE = re.compile(r"\b(?:IMAD|IMUL)(?:\.\w+)*\b")
_SCALAR_I2F_F2I_RE = re.compile(r"\b(?:I2F|F2I)(?:\.\w+)*\b")
_MUFU_RE = re.compile(r"\bMUFU(?:\.\w+)*\b")
_XU_SIMT_BIT_RE = re.compile(r"\b(?:POPC|FLO|BREV)(?:\.\w+)*\b")
_FP64_RE = re.compile(r"\b(?:DFMA|DADD|DMUL|DSETP|DMNMX)(?:\.\w+)*\b")
_UDP_OP_RE = re.compile(r"\b(?:U[A-Z0-9_.]+|REDUX(?:\.\w+)*|R2UR(?:\.\w+)*|S2UR(?:\.\w+)*|VOTEU(?:\.\w+)*)\b")
_PRMT_RE = re.compile(r"\b(?:PRMT|SHF|LOP3|BFE|BFI)(?:\.\w+)*\b")
_BAR_SYNC_RE = re.compile(r"\bBAR\.SYNC\b")
_ASYNC_LD_RE = re.compile(r"\b(?:LDGSTS|UTMALDG|UBLKCP|CP\.ASYNC)(?:\.\w+)*\b")
_FP_PIPE_RE = re.compile(r"\b(?:FFMA|FADD|FMUL)(?:\.\w+)*\b")
_HFMA2_RE = re.compile(r"\b(?:HFMA2|HADD2|HMUL2)(?:\.\w+)*\b")
_FXU_OP_RE = re.compile(
    r"\b(?:LOP3|PRMT|SHF|SHL|SHR|BFE|BFI|BMSK|IADD3|IADD|LEA|ISCADD|I2FP|F2IP|F2FP|I2I|I2IP|SGXT|ISETP|FMNMX|FSETP|SEL|MOV)(?:\.\w+)*\b"
)
_LSU_SMEM_RE = re.compile(r"\b(?:LDS|LDSM|STS|SHFL)(?:\.\w+)*\b")
_LSU_128B_RE = re.compile(r"\b(?:(?:LDS|STS|LDG|STG|LDGSTS)(?:\.\w+)*\.128|LDSM(?:\.\w+)*\.4)\b")
_LSU_64B_RE = re.compile(r"\b(?:(?:LDS|STS|LDG|STG)(?:\.\w+)*\.64|LDSM(?:\.\w+)*\.2)\b")
_PRED_PREFIX_RE = re.compile(r"^\s*(?:@!?U?P\d+\s+)?")
_INST_LINE_RE = re.compile(r"^(?:[0-9a-fA-F]+:\s*)?(?:@!?U?P\d+\s+)?[A-Z][A-Z0-9_.]+")


def _clean_sass_insn(raw: str) -> str:
    s = raw.replace("<entry>", "").replace("|<exit0>", "").replace("|<exit1>", "").strip()
    s = re.sub(r"^(?:\|?<[^>]+>)+", "", s).strip()
    s = re.sub(r"^/\*[0-9a-fA-F]+\*/\s*", "", s).strip()
    s = _PRED_PREFIX_RE.sub("", s)
    return s


def parse_bbcfg_graphs(dot_text: str) -> dict[str, dict[str, Any]]:
    """Parse `nvdisasm -bbcfg` DOT output into per-kernel basic-block instruction lists and CFG edges."""
    out: dict[str, dict[str, Any]] = {}
    parts = _DOT_SUBGRAPH_RE.split(dot_text)
    for i in range(1, len(parts) - 1, 2):
        sym = parts[i].strip()
        if sym.startswith("$__internal_"):
            continue
        body = parts[i + 1]
        depth = 1
        end_pos = len(body)
        for idx_c, ch in enumerate(body):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_pos = idx_c
                    break
        sub = body[:end_pos]
        nodes: dict[str, list[str]] = {}
        edges: dict[str, list[str]] = {}
        pending: str | None = None
        entry: str | None = None
        for raw_ln in sub.splitlines():
            s = raw_ln.strip()
            me = _DOT_EDGE_RE.match(s)
            if me:
                edges.setdefault(me.group(1), []).append(me.group(2))
                continue
            mid = re.fullmatch(r'"([^"]+)"', s)
            if mid:
                pending = mid.group(1)
                if entry is None:
                    entry = pending
                continue
            if s.startswith('[label="{') and pending is not None:
                inner = s[len('[label="{') :].rstrip('"]}')
                inner = (
                    inner.replace("\\l", "\n")
                    .replace("\\ ", " ")
                    .replace("\\[", "[")
                    .replace("\\]", "]")
                    .replace("\\<", "<")
                    .replace("\\>", ">")
                )
                insns: list[str] = []
                for il in inner.splitlines():
                    cleaned = _clean_sass_insn(il)
                    if cleaned and not cleaned.startswith(".") and not cleaned.endswith(":") and _INST_LINE_RE.match(cleaned):
                        insns.append(cleaned)
                nodes[pending] = insns
                pending = None
        if nodes:
            out[sym] = {"entry": entry or next(iter(nodes)), "nodes": nodes, "edges": edges}
    return out


def _compute_dominators(entry: str, all_nodes: set[str], preds: dict[str, set[str]]) -> dict[str, set[str]]:
    dom: dict[str, set[str]] = {n: ({entry} if n == entry else set(all_nodes)) for n in all_nodes}
    changed = True
    while changed:
        changed = False
        for n in all_nodes:
            if n == entry:
                continue
            ps = [p for p in preds.get(n, set()) if p in dom]
            if not ps:
                continue
            new_d = set.intersection(*(dom[p] for p in ps))
            new_d.add(n)
            if new_d != dom[n]:
                dom[n] = new_d
                changed = True
    return dom


def _extract_natural_loops(graph: dict[str, Any]) -> list[set[str]]:
    nodes = graph["nodes"]
    edges = graph["edges"]
    entry = graph["entry"]
    all_n = set(nodes)
    preds: dict[str, set[str]] = {n: set() for n in all_n}
    for u, vs in edges.items():
        if u not in all_n:
            continue
        for v in vs:
            if v in all_n:
                preds.setdefault(v, set()).add(u)
    dom = _compute_dominators(entry, all_n, preds)
    loops: list[set[str]] = []
    for u, vs in edges.items():
        if u not in all_n:
            continue
        for v in vs:
            if v in dom.get(u, set()):
                lp = {v}
                stack = [u]
                while stack:
                    cur = stack.pop()
                    if cur not in lp:
                        lp.add(cur)
                        for p in preds.get(cur, set()):
                            stack.append(p)
                loops.append(lp)
    return loops


def _imad_wide_ptr_indices(insns: list[str]) -> set[int]:
    """Identify `IMAD.WIDE` indices whose destination register pair feeds a global `[R*]` address."""
    n = len(insns)
    addr_regs: set[str] = set()
    defs_by_idx: list[set[str]] = [set() for _ in range(n)]
    srcs_by_idx: list[set[str]] = [set() for _ in range(n)]
    is_wide: list[bool] = [False] * n
    const_stride_wide: set[int] = set()
    for i, ins in enumerate(insns):
        toks = ins.split(None, 1)
        op_tok = toks[0]
        operands = toks[1] if len(toks) > 1 else ""
        op_parts = [p.strip() for p in operands.rstrip(";").split(",") if p.strip()]
        if op_parts:
            dm = _REG_RE.match(op_parts[0])
            if dm and not op_parts[0].startswith("["):
                rnum = int(dm.group(1))
                defs_by_idx[i].add(f"R{rnum}")
                if ".WIDE" in op_tok:
                    defs_by_idx[i].add(f"R{rnum + 1}")
        for bm in _BRACKET_RE.finditer(operands):
            if _MEM64_OP_RE.search(op_tok):
                for rm in _REG_RE.finditer(bm.group(1)):
                    addr_regs.add(f"R{int(rm.group(1))}")
        for sp in op_parts[1:]:
            for rm in _REG_RE.finditer(sp):
                srcs_by_idx[i].add(f"R{int(rm.group(1))}")
        if _IMAD_WIDE_HI_RE.search(op_tok) and ".WIDE" in op_tok:
            is_wide[i] = True
            if len(op_parts) >= 4 and (op_parts[-1].startswith("c[") or op_parts[2].startswith("c[")):
                const_stride_wide.add(i)
    # Backward dataflow propagation of 64-bit address registers inside the loop body.
    live = set(addr_regs)
    ptr_idxs = set(const_stride_wide)
    for _ in range(4):
        changed = False
        for i in range(n - 1, -1, -1):
            if defs_by_idx[i] & live:
                if is_wide[i] and i not in ptr_idxs:
                    ptr_idxs.add(i)
                    changed = True
                before = len(live)
                live |= srcs_by_idx[i]
                if len(live) > before:
                    changed = True
        if not changed:
            break
    return ptr_idxs


def _tc_equiv_weight(op_tok: str) -> int:
    """Return `mma_equiv_x2` instruction weight from `config/hw_pipe_model.toml`."""
    if not _TC_OP_RE.search(op_tok):
        return 0
    if any(k in op_tok for k in ("IGMMA", "HGMMA", "WGMMA", "GMMA", "UTCIMMA", "UTCOMMA", "UTCMMA")):
        return int(_OP_W["wgmma_tcgen05_x2"])
    if any(k in op_tok for k in ("16832", "16864", "OMMA")):
        return int(_OP_W["imma_16832_16864_omma_x2"])
    return int(_OP_W["default_mma_x2"])


def _count_sass_ops(insns: list[str]) -> dict[str, Any]:
    c: dict[str, Any] = {
        "total": len(insns),
        "non_udp_insts": 0,
        "tc_ops": 0,
        "tc_equiv_ops": 0,
        "dp4a_ops": 0,
        "ldg_ops": 0,
        "ldg_ef_ops": 0,
        "mem_vec_ops": 0,
        "byte_wide_ops": 0,
        "imad_lo_ops": 0,
        "imad_wide_hi_ops": 0,
        "imad_ptr_ops": 0,
        "scalar_i2f_f2i_ops": 0,
        "mufu_ops": 0,
        "xu_bit_ops": 0,
        "fp64_ops": 0,
        "alu_unpack_ops": 0,
        "bar_sync_ops": 0,
        "async_ld_ops": 0,
        "fp_pipe_ops": 0,
        "hfma2_ops": 0,
        "fxu_ops": 0,
        "int_alu_ops": 0,
        "lsu_smem_ops": 0,
        "lsu_smem_wf": 0.0,
    }
    wf128 = float(_OP_W["lsu_wf_128b"])
    wf64 = float(_OP_W["lsu_wf_64b"])
    wf32 = float(_OP_W["lsu_wf_32b"])
    ptr_wide = _imad_wide_ptr_indices(insns)
    for idx, ins in enumerate(insns):
        toks = ins.split(None, 1)
        op_tok = toks[0]
        is_udp = bool(_UDP_OP_RE.match(op_tok)) and not bool(_TC_OP_RE.search(op_tok)) and not bool(_ASYNC_LD_RE.search(op_tok))
        if not is_udp:
            c["non_udp_insts"] += 1
        w_tc = _tc_equiv_weight(op_tok)
        if w_tc:
            c["tc_ops"] += 1
            c["tc_equiv_ops"] += w_tc
        if _DP4A_OP_RE.search(op_tok):
            c["dp4a_ops"] += 1
        if _LDG_ANY_RE.search(op_tok):
            c["ldg_ops"] += 1
        if _LDG_EF_RE.search(op_tok):
            c["ldg_ef_ops"] += 1
        if _MEM_VEC_RE.search(op_tok):
            c["mem_vec_ops"] += 1
        if _BYTE_WIDE_RE.search(op_tok):
            c["byte_wide_ops"] += 1
        if _IMAD_WIDE_HI_RE.search(op_tok):
            if idx in ptr_wide:
                c["imad_ptr_ops"] += 1
            else:
                c["imad_wide_hi_ops"] += 1
        elif _IMAD_LO_RE.search(op_tok) and not op_tok.startswith("IMAD.MOV") and idx not in ptr_wide and not is_udp:
            c["imad_lo_ops"] += 1
        if _SCALAR_I2F_F2I_RE.search(op_tok):
            c["scalar_i2f_f2i_ops"] += 1
        if _MUFU_RE.search(op_tok):
            c["mufu_ops"] += 1
        if _XU_SIMT_BIT_RE.search(op_tok) and not is_udp:
            c["xu_bit_ops"] += 1
        if _FP64_RE.search(op_tok):
            c["fp64_ops"] += 1
        if _PRMT_RE.search(op_tok) and not is_udp:
            c["alu_unpack_ops"] += 1
        if _BAR_SYNC_RE.search(op_tok):
            c["bar_sync_ops"] += 1
        if _ASYNC_LD_RE.search(op_tok):
            c["async_ld_ops"] += 1
        if _FP_PIPE_RE.search(op_tok) and not is_udp:
            c["fp_pipe_ops"] += 1
        if _HFMA2_RE.search(op_tok) and not is_udp:
            c["hfma2_ops"] += 1
        if _FXU_OP_RE.search(op_tok) and not is_udp:
            c["fxu_ops"] += 1
            c["int_alu_ops"] += 1
        elif _IMAD_LO_RE.search(op_tok) and idx not in ptr_wide and not is_udp:
            c["int_alu_ops"] += 1
        if _LSU_SMEM_RE.search(op_tok):
            c["lsu_smem_ops"] += 1
            if _LSU_128B_RE.search(op_tok):
                c["lsu_smem_wf"] += wf128
            elif _LSU_64B_RE.search(op_tok):
                c["lsu_smem_wf"] += wf64
            else:
                c["lsu_smem_wf"] += wf32
        elif _ASYNC_LD_RE.search(op_tok):
            c["lsu_smem_wf"] += wf128
        if _TC_OP_RE.search(op_tok):
            if any(k in op_tok for k in ("IGMMA", "HGMMA", "WGMMA", "GMMA")):
                c["lsu_smem_wf"] += float(_OP_W["wgmma_ss_wf"])
            elif any(k in op_tok for k in ("UTCIMMA", "UTCOMMA", "UTCMMA")):
                c["lsu_smem_wf"] += float(_OP_W["tcgen05_smem_wf"])
    return c


def analyze_bbcfg_dot(dot_text: str, *, kernel_re: str | None = None) -> dict[str, dict[str, Any]]:
    """Extract hot-loop SASS pipe metrics for every kernel in `nvdisasm -bbcfg` DOT output."""
    graphs = parse_bbcfg_graphs(dot_text)
    pat = re.compile(kernel_re) if kernel_re else None
    results: dict[str, dict[str, Any]] = {}
    for sym, g in graphs.items():
        if pat and not pat.search(sym):
            continue
        all_insns = [ins for bl in g["nodes"].values() for ins in bl]
        full_c = _count_sass_ops(all_insns)
        loops = _extract_natural_loops(g)
        if loops:
            g_nodes = g["nodes"]

            def _lp_key(lp: set[str], nodes: dict[str, list[str]] = g_nodes) -> tuple[int, float, int, int, int, int]:
                l_ins = [ins for n in lp for ins in nodes[n]]
                tc_n = sum(1 for ins in l_ins if _TC_OP_RE.search(ins.split()[0]))
                dp_n = sum(1 for ins in l_ins if _DP4A_OP_RE.search(ins.split()[0]))
                mv_n = sum(1 for ins in l_ins if _MEM_VEC_RE.search(ins.split()[0]))
                ldg_n = sum(1 for ins in l_ins if _LDG_ANY_RE.search(ins.split()[0]))
                tot_n = max(1, len(l_ins))
                return (1 if tc_n > 0 else 0, round(tc_n / tot_n, 5), tc_n, dp_n + mv_n, ldg_n, -len(lp))

            best_lp = max(loops, key=_lp_key)
            hot_insns = [ins for n in best_lp for ins in g["nodes"][n]]
            has_loop = True
            loop_blocks = len(best_lp)
        else:
            hot_insns = all_insns
            has_loop = False
            loop_blocks = len(g["nodes"])
        hc = _count_sass_ops(hot_insns)
        # Separate TC-issuing basic blocks from cold branch/aux-staging blocks inside the natural loop.
        if has_loop:
            tc_nodes = [n for n in best_lp if any(_TC_OP_RE.search(ins.split()[0]) for ins in g["nodes"][n])]
        else:
            tc_nodes = []
        tc_insns = [ins for n in tc_nodes for ins in g["nodes"][n]] if tc_nodes else hot_insns
        tc_c = _count_sass_ops(tc_insns) if tc_nodes else hc
        tc_tot = max(1, tc_c["total"])
        tot = max(1, hc["total"])
        useful = max(1, hc["tc_ops"] + hc["dp4a_ops"] + hc["mem_vec_ops"] + hc["ldg_ops"])
        overhead = hc["imad_wide_hi_ops"] + hc["scalar_i2f_f2i_ops"] + hc["mufu_ops"] + hc["alu_unpack_ops"]
        results[sym] = {
            "has_hot_loop": has_loop,
            "loop_blocks": loop_blocks,
            "icache_insts": full_c["total"],
            "hot_insts": hc["total"],
            "tc_ops": hc["tc_ops"],
            "tc_equiv_ops": hc["tc_equiv_ops"],
            "dp4a_ops": hc["dp4a_ops"],
            "dp4a_share": round(hc["dp4a_ops"] / tot, 4),
            "ldg_ops": hc["ldg_ops"],
            "ldg_ef_ops": hc["ldg_ef_ops"],
            "mem_vec_ops": hc["mem_vec_ops"],
            "tc_ops_share": round(hc["tc_ops"] / tot, 4),
            "tc_equiv_share": round(hc["tc_equiv_ops"] / tot, 4),
            "tc_blk_blocks": len(tc_nodes),
            "tc_blk_insts": tc_c["total"],
            "tc_blk_equiv_ops": tc_c["tc_equiv_ops"],
            "tc_blk_equiv_share": round(tc_c["tc_equiv_ops"] / tc_tot, 4),
            "tc_blk_non_udp_insts": tc_c["non_udp_insts"],
            "tc_blk_fxu_ops": tc_c["fxu_ops"],
            "tc_blk_imad_lo_ops": tc_c["imad_lo_ops"],
            "tc_blk_imad_wide_ops": tc_c["imad_wide_hi_ops"],
            "tc_blk_int_ops": tc_c["int_alu_ops"],
            "tc_blk_fp_ops": tc_c["fp_pipe_ops"],
            "tc_blk_hfma2_ops": tc_c["hfma2_ops"],
            "tc_blk_xu_ops": tc_c["mufu_ops"] + tc_c["scalar_i2f_f2i_ops"] + tc_c["xu_bit_ops"],
            "tc_blk_fp64_ops": tc_c["fp64_ops"],
            "tc_blk_lsu_ops": tc_c["lsu_smem_ops"],
            "tc_blk_lsu_wf": round(float(tc_c["lsu_smem_wf"]), 2),
            "loop_fp_ops": hc["fp_pipe_ops"],
            "loop_non_udp_insts": hc["non_udp_insts"],
            "loop_fxu_ops": hc["fxu_ops"],
            "loop_imad_lo_ops": hc["imad_lo_ops"],
            "loop_xu_ops": hc["mufu_ops"] + hc["scalar_i2f_f2i_ops"] + hc["xu_bit_ops"],
            "loop_fp64_ops": hc["fp64_ops"],
            "loop_lsu_wf": round(float(hc["lsu_smem_wf"]), 2),
            "mem_vec_share": round(hc["mem_vec_ops"] / tot, 4),
            "alu_overhead_ratio": round(overhead / useful, 4),
            "barrier_density": hc["bar_sync_ops"],
            "byte_wide_ops": hc["byte_wide_ops"],
            "imad_wide_hi_ops": hc["imad_wide_hi_ops"],
            "imad_ptr_ops": hc["imad_ptr_ops"],
            "scalar_i2f_f2i_ops": hc["scalar_i2f_f2i_ops"],
            "mufu_ops": hc["mufu_ops"],
            "uses_async_load": bool(hc["async_ld_ops"] > 0 or full_c["async_ld_ops"] > 0),
            "async_ld_ops": hc["async_ld_ops"],
        }
    return results


def analyze_cubin_hot_loop(cubin_path: Path, *, kernel_re: str | None = None, timeout: int = 60) -> dict[str, dict[str, Any]]:
    """Run real `nvdisasm -bbcfg` on a compiled `.cubin` and return per-kernel hot-loop pipe metrics."""
    nvdis = find_nvidia_bin_optional("nvdisasm")
    if not nvdis:
        raise RuntimeError("nvdisasm not found on host; cannot run offline hot-loop audit.")
    proc = subprocess.run([nvdis, "-bbcfg", str(cubin_path)], capture_output=True, text=True, check=False, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"nvdisasm -bbcfg failed rc={proc.returncode}: {(proc.stderr or '').strip()[:300]}")
    return analyze_bbcfg_dot(proc.stdout, kernel_re=kernel_re)


def rung_confidence_tag(rung: str) -> str:
    """Return honest predictor confidence tier from `config/hw_pipe_model.toml`."""
    p = _PIPES_CFG.get(rung) or _PIPES_CFG["r2b_ada"]
    return str(p["confidence"])


def _rung_pipe_spec(rung: str) -> dict[str, Any]:
    return dict(_PIPES_CFG.get(rung) or _PIPES_CFG["r2b_ada"])


def compute_offline_roofline_score(
    *,
    rung: str,
    kernel_class: str,
    hot_metrics: dict[str, Any],
    bm: int = 0,
    bn: int = 0,
    bk: int = 0,
    stages: int = 0,
    occ_pct: float = 0.0,
    stack_bytes: int = 0,
    spill_stores: int = 0,
    spill_loads: int = 0,
    occ_cliff: Any = None,
    dram_roof_pct: float | None = None,
) -> dict[str, Any]:
    """Compute pure hardware-pipe roofline SOL% bound and limiting pipe from `config/hw_pipe_model.toml`."""
    cap = RUNG_CAPABILITY_DAG.get(rung) or RUNG_CAPABILITY_DAG["r2b_ada"]
    ps = _rung_pipe_spec(rung)
    sm_num = int(cap["sm_num"])
    compute_classes = set(_RL_CFG["compute_classes"])
    dp4a_classes = set(_RL_CFG["dp4a_classes"])
    is_compute = kernel_class in compute_classes
    zero_spill = (int(stack_bytes) == 0 and int(spill_stores) == 0 and int(spill_loads) == 0)
    occ_cliff_free = (occ_cliff is None)
    tile_reuse = (float(bm * bn) / float(bm + bn)) if (bm > 0 and bn > 0) else 0.0
    async_min_sm = int(_RL_CFG["async_required_min_sm"])
    async_overlap_ok = bool(hot_metrics.get("uses_async_load")) if (is_compute and sm_num >= async_min_sm) else True
    smsp_saturation_ok = float(occ_pct) >= float(
        _RL_CFG["occ_compute_min_pct"] if is_compute else _RL_CFG["occ_memory_min_pct"]
    )

    tc_sh = float(hot_metrics.get("tc_ops_share") or 0.0)
    tc_eq_sh = float(hot_metrics.get("tc_equiv_share") or tc_sh)
    dp4a_n = float(hot_metrics.get("dp4a_ops") or 0.0)
    ldg_n = float(hot_metrics.get("ldg_ops") or 0.0)
    ldg_ef_n = float(hot_metrics.get("ldg_ef_ops") or 0.0)
    mv_sh = float(hot_metrics.get("mem_vec_share") or 0.0)
    alu_ov = float(hot_metrics.get("alu_overhead_ratio") or 0.0)
    bar_d = int(hot_metrics.get("barrier_density") or 0)
    icache = int(hot_metrics.get("icache_insts") or 0)

    mma_cyc = float(ps["mma_cyc"])
    dp4a_cyc = float(ps["dp4a_cyc"])
    imad_cyc = float(ps["imad_cyc"])
    alu_cyc = float(ps["alu_cyc"])
    fma_cyc = float(ps["fma_cyc"])
    sfu_cyc = float(ps["sfu_cyc"])
    fp64_cyc = float(ps["fp64_cyc"])
    lsu_wf_cyc = float(ps["lsu_wf_cyc"])
    lsu_shared_cyc = float(_OP_W["lsu_sm_shared_inst_cyc"])
    bar_cyc_cost = float(ps["bar_sync_cyc"])
    issue_cyc_cost = float(ps["issue_cyc"])
    fp_int_shared = float(ps["fp_int_shared"])
    imma_fp32_shared = bool(ps["imma_fp32_shared"])
    max_warps_smsp = max(1.0, float(ps["max_warps_per_sm"]) / max(1.0, float(ps["subcores_per_sm"])))
    active_warps_smsp = max(1.0, max_warps_smsp * (float(occ_pct) / 100.0)) if float(occ_pct) > 0.0 else 2.0

    ic_hard = int(_RL_CFG["icache_hard_limit_insts"])
    ic_pen = float(_RL_CFG["icache_cliff_penalty_pct"])
    spill_pen = float(_RL_CFG["spill_penalty_pct"])
    max_sol = float(_RL_CFG["max_est_sol_pct"])
    min_sol = float(_RL_CFG["min_est_sol_pct"])
    limiting_pipe = "dram"

    if is_compute and kernel_class in dp4a_classes:
        fxu_n = float(hot_metrics.get("loop_fxu_ops") or hot_metrics.get("tc_blk_int_ops") or 0.0)
        imad_n = float(hot_metrics.get("loop_imad_lo_ops") or 0.0)
        imad_w = float(hot_metrics.get("imad_wide_hi_ops") or 0.0)
        fp_n = float(hot_metrics.get("loop_fp_ops") or 0.0)
        xu_n = float(hot_metrics.get("loop_xu_ops") or 0.0)
        fp64_n = float(hot_metrics.get("loop_fp64_ops") or 0.0)
        lsu_wf = float(hot_metrics.get("loop_lsu_wf") or hot_metrics.get("tc_blk_lsu_ops") or 0.0)
        lsu_inst = float(hot_metrics.get("tc_blk_lsu_ops") or 0.0)
        non_udp = float(hot_metrics.get("loop_non_udp_insts") or hot_metrics.get("hot_insts") or 1.0)
        useful_cyc = max(1.0, dp4a_n * dp4a_cyc)
        imad_tot = imad_n * imad_cyc + imad_w * (2.0 * imad_cyc) + useful_cyc
        fp_tot = fp_n * fma_cyc
        pipes = {
            "dp4a": useful_cyc,
            "fxu": fxu_n * alu_cyc,
            "fmai": max(fp_tot, imad_tot, fp_int_shared * imad_tot + fp_tot),
            "xu": xu_n * sfu_cyc,
            "fp64": fp64_n * fp64_cyc,
            "lsu_smem": max(lsu_wf * lsu_wf_cyc, lsu_inst * lsu_shared_cyc),
            "issue": non_udp * issue_cyc_cost,
            "barrier": (bar_d * bar_cyc_cost) / active_warps_smsp,
        }
        limiting_pipe = max(pipes, key=lambda k: pipes[k])
        eta_pipe = (useful_cyc / max(pipes.values())) if dp4a_n > 0.0 else float(_RL_CFG["dp4a_missing_floor_eta"])
        penalty = (ic_pen if icache > ic_hard else 0.0) + (spill_pen if not zero_spill else 0.0)
        est_sol = max(min_sol, min(max_sol, 100.0 * eta_pipe - penalty))
    elif is_compute:
        has_blk_counts = any(k in hot_metrics for k in ("tc_blk_fxu_ops", "tc_blk_int_ops", "tc_blk_fp_ops", "tc_blk_lsu_ops"))
        tc_eq_n = float(hot_metrics.get("tc_blk_equiv_ops") or hot_metrics.get("tc_equiv_ops") or 0.0)
        if has_blk_counts and tc_eq_n > 0.0:
            cold_w = float(_RL_CFG["cold_loop_branch_weight"])
            def _eff_loop(blk_k: str, loop_k: str, fallback: float = 0.0) -> float:
                bv = float(hot_metrics.get(blk_k) if blk_k in hot_metrics else fallback)
                lv = float(hot_metrics.get(loop_k) if loop_k in hot_metrics else bv)
                return bv + cold_w * max(0.0, lv - bv)

            fxu_n = _eff_loop("tc_blk_fxu_ops", "loop_fxu_ops", float(hot_metrics.get("tc_blk_int_ops") or 0.0))
            imad_n = _eff_loop("tc_blk_imad_lo_ops", "loop_imad_lo_ops")
            imad_w = float(hot_metrics.get("imad_wide_hi_ops") or hot_metrics.get("tc_blk_imad_wide_ops") or 0.0)
            fp_blk_n = float(hot_metrics.get("tc_blk_fp_ops") or 0.0)
            fp_loop_n = float(hot_metrics.get("loop_fp_ops") or fp_blk_n)
            eff_fp_n = fp_blk_n + cold_w * max(0.0, fp_loop_n - fp_blk_n)
            hfma2_n = float(hot_metrics.get("tc_blk_hfma2_ops") or 0.0)
            xu_n = _eff_loop("tc_blk_xu_ops", "loop_xu_ops")
            fp64_n = _eff_loop("tc_blk_fp64_ops", "loop_fp64_ops")
            lsu_n = float(hot_metrics.get("tc_blk_lsu_ops") or 0.0)
            lsu_wf = _eff_loop("tc_blk_lsu_wf", "loop_lsu_wf", lsu_n)
            non_udp = _eff_loop(
                "tc_blk_non_udp_insts",
                "loop_non_udp_insts",
                float(hot_metrics.get("tc_blk_insts") or (fxu_n + eff_fp_n + lsu_n + tc_eq_n * 0.5)),
            )

            tc_cyc = max(1.0, tc_eq_n * 0.5 * mma_cyc)
            fxu_cyc = fxu_n * alu_cyc
            imad_tot = imad_n * imad_cyc + imad_w * (2.0 * imad_cyc)
            fp_tot = eff_fp_n * fma_cyc + hfma2_n * max(fma_cyc, 2.0)
            fmai_cyc = max(fp_tot, imad_tot, fp_int_shared * imad_tot + fp_tot)
            # On sm_86/89/120a (`imma_fp32_shared = true`), IMMA and FP32 FMA contend on the shared datapath.
            tc_effective_cyc = (tc_cyc + fp_tot) if imma_fp32_shared else tc_cyc
            # Shared LSU/SMEM path: max(128B wavefront bandwidth, SM-wide 0.5 inst/clk arbitration).
            lsu_smem_cyc = max(lsu_wf * lsu_wf_cyc, lsu_n * lsu_shared_cyc)
            pipes = {
                "tc": tc_effective_cyc,
                "fxu": fxu_cyc,
                "fmai": fmai_cyc,
                "xu": xu_n * sfu_cyc,
                "fp64": fp64_n * fp64_cyc,
                "lsu_smem": lsu_smem_cyc,
                "issue": non_udp * issue_cyc_cost,
                "barrier": (bar_d * bar_cyc_cost) / active_warps_smsp,
            }
            limiting_pipe = max(pipes, key=lambda k: pipes[k])
            eta_pipe = tc_cyc / max(pipes.values())
            overlap_f = 1.0
            if not async_overlap_ok and sm_num >= async_min_sm:
                overlap_f *= float(_RL_CFG["no_async_overlap_factor"])
            elif stages == 2:
                overlap_f *= float(_RL_CFG["two_stage_pipeline_factor"])
            penalty = (ic_pen if icache > ic_hard else 0.0) + (spill_pen if not zero_spill else 0.0)
            pipe_sol = 100.0 * eta_pipe * overlap_f - penalty
            if dram_roof_pct is not None and float(dram_roof_pct) > 0.0 and float(dram_roof_pct) < pipe_sol:
                limiting_pipe = "dram_roofline"
                pipe_sol = float(dram_roof_pct)
            est_sol = max(min_sol, min(max_sol, pipe_sol))
        else:
            # Fallback for synthetic summary metrics without basic-block pipe counts.
            limiting_pipe = "tc"
            base = min(
                float(_RL_CFG["fallback_base_cap_pct"]),
                tc_eq_sh * float(_RL_CFG["fallback_tc_share_scale"])
                + (min(tile_reuse, float(_RL_CFG["fallback_reuse_cap"])) / float(_RL_CFG["fallback_reuse_cap"]))
                * float(_RL_CFG["fallback_reuse_bonus"]),
            )
            if not async_overlap_ok:
                base *= float(_RL_CFG["no_async_overlap_factor"])
            penalty = min(
                float(_RL_CFG["fallback_penalty_cap_pct"]),
                alu_ov * float(_RL_CFG["fallback_alu_penalty_scale"])
                + max(0, bar_d - int(_RL_CFG["fallback_bar_free_count"])) * float(_RL_CFG["fallback_bar_penalty_scale"])
                + (ic_pen if icache > ic_hard else 0.0),
            )
            if not zero_spill:
                penalty += spill_pen
            occ_bonus = min(
                float(_RL_CFG["fallback_occ_bonus_cap"]),
                float(occ_pct) * float(_RL_CFG["fallback_occ_bonus_scale"]),
            )
            est_sol = max(min_sol, min(max_sol, base - penalty + occ_bonus))
    else:
        # Memory-bound streaming model driven by Little's Law occupancy hiding and hardware pipe limits.
        limiting_pipe = "dram"
        real_bad = (
            float(hot_metrics.get("imad_wide_hi_ops") or 0) * float(_RL_CFG["mem_bad_imad_wide_penalty"])
            + float(hot_metrics.get("scalar_i2f_f2i_ops") or 0) * float(_RL_CFG["mem_bad_scalar_conv_penalty"])
            + float(hot_metrics.get("mufu_ops") or 0) * float(_RL_CFG["mem_bad_mufu_penalty"])
            + float(hot_metrics.get("byte_wide_ops") or 0) * float(_RL_CFG["mem_bad_byte_wide_penalty"])
            + max(0, bar_d) * float(_RL_CFG["mem_bad_bar_sync_penalty"])
        )
        hide_occ = float(_RL_CFG["mem_latency_hide_occ_pct"])
        occ_eff = (
            float(_RL_CFG["mem_occ_floor_factor"])
            + float(_RL_CFG["mem_occ_gain_factor"]) * min(1.0, float(occ_pct) / hide_occ)
        ) if float(occ_pct) > 0.0 else float(_RL_CFG["mem_occ_unknown_factor"])
        vec_eff = float(_RL_CFG["mem_vec_floor_factor"]) + float(_RL_CFG["mem_vec_gain_factor"]) * min(
            1.0, mv_sh / float(_RL_CFG["mem_vec_sat_share"])
        )
        ef_factor = (
            float(_RL_CFG["mem_no_ef_penalty_factor"])
            if (kernel_class == "gemv" and sm_num >= async_min_sm and ldg_n > 0.0 and ldg_ef_n == 0.0)
            else 1.0
        )
        unpack_drag = (
            max(0.0, alu_ov - float(_RL_CFG["mem_alu_free_window"])) * float(_RL_CFG["mem_alu_drag_slope"])
            + max(0, icache - int(_RL_CFG["icache_soft_limit_insts"])) * float(_RL_CFG["icache_soft_slope_per_inst"])
        )
        # Hardware dp4a throughput ratio on rungs where dp4a_cyc > dp4a_baseline_cyc (e.g. sm_120a 4.0 cyc/inst).
        dp4a_base = float(_RL_CFG["dp4a_baseline_cyc"])
        dp4a_drag = (
            (dp4a_cyc - dp4a_base) * float(_RL_CFG["dp4a_throttle_penalty_per_cyc"])
            if (dp4a_cyc > dp4a_base and dp4a_n > 0.0 and tc_sh == 0.0)
            else 0.0
        )
        if dp4a_drag > 0.0:
            limiting_pipe = "dp4a_throttle"
        elif real_bad > 0.0:
            limiting_pipe = "scalar_stall"
        penalty = min(
            float(_RL_CFG["mem_penalty_cap_pct"]),
            real_bad + unpack_drag + dp4a_drag + (ic_pen if icache > ic_hard else 0.0),
        )
        if not zero_spill:
            penalty += spill_pen
        est_sol = max(min_sol, min(max_sol, float(_RL_CFG["mem_peak_sol_cap_pct"]) * occ_eff * vec_eff * ef_factor - penalty))

    return {
        "rung": rung,
        "sm_num": sm_num,
        "kernel_class": kernel_class,
        "confidence": rung_confidence_tag(rung),
        "est_sol_pct": round(est_sol, 2),
        "limiting_pipe": limiting_pipe,
        "tile_reuse": round(tile_reuse, 2),
        "async_overlap_ok": async_overlap_ok,
        "smsp_saturation_ok": smsp_saturation_ok,
        "occ_cliff_free": occ_cliff_free,
        "zero_spill": zero_spill,
        "tc_ops_share": tc_sh,
        "tc_equiv_share": tc_eq_sh,
        "mem_vec_share": mv_sh,
        "alu_overhead_ratio": alu_ov,
        "barrier_density": bar_d,
        "icache_insts": icache,
    }


def check_offline_roofline_floor(
    *,
    rung: str,
    kernel_class: str,
    hot_metrics: dict[str, Any],
    stack_bytes: int = 0,
    spill_stores: int = 0,
    spill_loads: int = 0,
    occ_cliff: Any = None,
    pure_int: bool = True,
    require_async_gemm: bool = False,
    min_tc_share: float | None = None,
) -> tuple[bool, list[str]]:
    """Fail-closed `OFFLINE_ROOFLINE_FLOOR` gate across all 9 CUDA rungs (thresholds from `config/hw_pipe_model.toml`)."""
    cap = RUNG_CAPABILITY_DAG.get(rung) or RUNG_CAPABILITY_DAG["r2b_ada"]
    sm_num = int(cap["sm_num"])
    eff_min_tc = float(_PG_THR["min_tc_share"]) if min_tc_share is None else float(min_tc_share)
    max_ic = int(_PG_THR["max_icache_insts"])
    async_min_sm = int(_RL_CFG["async_required_min_sm"])
    fails: list[str] = []
    if int(stack_bytes) > 0 or int(spill_stores) > 0 or int(spill_loads) > 0:
        fails.append(f"OFFLINE_ROOFLINE_FLOOR: non-zero spill/stack (stack={stack_bytes}, st={spill_stores}, ld={spill_loads}).")
    if occ_cliff is not None:
        fails.append(f"OFFLINE_ROOFLINE_FLOOR: occupancy cliff detected ({occ_cliff}).")
    icache = int(hot_metrics.get("icache_insts") or 0)
    if icache > max_ic:
        fails.append(f"OFFLINE_ROOFLINE_FLOOR: icache_insts={icache} > {max_ic}.")
    if int(hot_metrics.get("byte_wide_ops") or 0) > 0:
        fails.append(f"OFFLINE_ROOFLINE_FLOOR: byte-wide LDG/LDS/STS inside hot loop ({hot_metrics['byte_wide_ops']}).")
    if int(hot_metrics.get("imad_wide_hi_ops") or 0) > 0:
        fails.append(f"OFFLINE_ROOFLINE_FLOOR: IMAD.WIDE/HI inside hot loop ({hot_metrics['imad_wide_hi_ops']}).")
    if pure_int and int(hot_metrics.get("scalar_i2f_f2i_ops") or 0) > 0:
        fails.append(f"OFFLINE_ROOFLINE_FLOOR: scalar I2F/F2I inside pure-INT hot loop ({hot_metrics['scalar_i2f_f2i_ops']}).")
    if kernel_class in set(_RL_CFG["dp4a_classes"]) and int(hot_metrics.get("dp4a_ops") or 0) <= 0:
        fails.append(f"OFFLINE_ROOFLINE_FLOOR: missing IDP.4A instructions in hot loop for {kernel_class}.")
    if kernel_class in set(_RL_CFG["tc_floor_classes"]):
        eff_sh = (
            float(hot_metrics.get("tc_equiv_share") or hot_metrics.get("tc_ops_share") or 0.0)
            if kernel_class in set(_RL_CFG["tc_equiv_floor_classes"])
            else float(hot_metrics.get("tc_ops_share") or 0.0)
        )
        if eff_sh < eff_min_tc:
            fails.append(f"OFFLINE_ROOFLINE_FLOOR: tc_ops_share={eff_sh:.4f} < {eff_min_tc:.4f} for {kernel_class}.")
        if require_async_gemm and sm_num >= async_min_sm and not bool(hot_metrics.get("uses_async_load")):
            fails.append(f"OFFLINE_ROOFLINE_FLOOR: missing native async load (LDGSTS/UTMALDG/UBLKCP) on {rung} (sm_{sm_num}).")
    return (len(fails) == 0), fails


def validate_predictor_against_live(
    records: list[dict[str, Any]],
    *,
    max_median_abs_err_pct: float | None = None,
    max_top1_regret_pct: float | None = None,
    require_ranking: bool = False,
) -> dict[str, Any]:
    """Validate offline SOL% predictor ranking & calibration on L2-cold live measurements."""
    eff_max_err = float(_PG_THR["predictor_max_median_abs_err_pct"]) if max_median_abs_err_pct is None else float(max_median_abs_err_pct)
    eff_max_reg = float(_PG_THR["predictor_max_top1_regret_pct"]) if max_top1_regret_pct is None else float(max_top1_regret_pct)
    if not records:
        return {"passed": False, "errors": ["PREDICTOR_MISCALIBRATED: empty validation set."]}
    abs_errs = [abs(float(r["est_sol_pct"]) - float(r["actual_sol_pct"])) for r in records]
    med_err = float(statistics.median(abs_errs))
    # Group by (role, shape) to compute top-1 ranking regret against actual winner.
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(str(r.get("group") or "default"), []).append(r)
    max_regret = 0.0
    regret_details: list[dict[str, Any]] = []
    for grp, items in groups.items():
        if len(items) < 2:
            continue
        best_actual = max(items, key=lambda x: float(x["actual_sol_pct"]))
        best_pred = max(items, key=lambda x: float(x["est_sol_pct"]))
        act_top = float(best_actual["actual_sol_pct"])
        pred_act = float(best_pred["actual_sol_pct"])
        regret = ((act_top - pred_act) / act_top * 100.0) if act_top > 0.0 else 0.0
        max_regret = max(max_regret, regret)
        regret_details.append({"group": grp, "regret_pct": round(regret, 2), "pred": best_pred.get("symbol"), "actual": best_actual.get("symbol")})

    errs: list[str] = []
    if med_err > eff_max_err:
        errs.append(f"PREDICTOR_MISCALIBRATED: median |est_sol_pct - actual_sol_pct| = {med_err:.2f}% > {eff_max_err:.2f}%.")
    if require_ranking and not regret_details:
        errs.append("PREDICTOR_MISCALIBRATED: no multi-variant group (>=2 variants) evaluated for top-1 ranking.")
    if max_regret > eff_max_reg:
        errs.append(f"PREDICTOR_MISCALIBRATED: top-1 ranking regret = {max_regret:.2f}% > {eff_max_reg:.2f}%.")
    return {
        "passed": len(errs) == 0,
        "median_abs_err_pct": round(med_err, 2),
        "max_top1_regret_pct": round(max_regret, 2),
        "regret_details": regret_details,
        "errors": errs,
    }

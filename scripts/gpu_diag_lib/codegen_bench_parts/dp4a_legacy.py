"""CPU FP64 parity and `--plant-fault` benchmark harnesses for legacy tiled `dp4a` GEMM and FlashPrefill."""
from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_dp4a_tiled_gemm(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    th = int(cand["threads"])
    return load_bench_tmpl("bench_gemm.cu.tmpl", "imma_dp4a_tiled", P0=th, P1=kname)


def _bench_dp4a_flash_prefill(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    th = int(cand["threads"])
    w_cta = th // 32
    hd = int(cand.get("head_dim") or 128)
    sf = str(cand.get("scale_fmt") or plan.get("scale_fmt") or "ue8m7")
    sf_mode = {"ue8m7": 0, "f16": 1, "e8m0": 2, "ue5m3": 3}[sf]
    sc_bytes = 2 if sf in ("ue8m7", "f16") else 1
    sc_ctype = "uint16_t" if sc_bytes == 2 else "uint8_t"
    return load_bench_tmpl("bench_attn_prefill_verify.cu.tmpl", "attn_prefill_dp4a", P0=hd, P1=sf_mode, P2=sc_ctype, P3=sc_ctype, P4=sc_ctype, P5=sc_ctype, P6=sc_bytes, P7=sc_bytes, P8=sc_bytes, P9=sc_bytes, P10=sc_ctype, P11=sc_ctype, P12=sc_bytes, P13=w_cta - 1, P14=w_cta, P15=th, P16=kname, P17=sf)

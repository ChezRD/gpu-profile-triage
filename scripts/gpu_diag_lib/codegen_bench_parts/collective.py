"""CPU FP64 parity + `--plant-fault` harness emitters for collective ops."""
from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_collective(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    q = str(plan["quant"])
    th = int(cand["threads"])
    if q == "allreduce_1shot_2shot":
        return load_bench_tmpl("bench_vision_collective.cu.tmpl", "collective_allreduce", P0=kname, P1=th, P2=kname, P3=th, P4=kname, P5=th)
    if q == "moe_alltoall":
        return load_bench_tmpl("bench_vision_collective.cu.tmpl", "collective_moe_alltoall", P0=kname, P1=th)
    raise ValueError(f"Unsupported collective mode `{q}` for bench harness")

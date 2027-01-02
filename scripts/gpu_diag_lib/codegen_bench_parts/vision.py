"""CPU FP64 parity + `--plant-fault` harness emitters for multimodal vision kernels."""
from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_vision(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    q = str(plan["quant"])
    th = int(cand["threads"])
    if q == "patch_embed_conv":
        return load_bench_tmpl("bench_vision_collective.cu.tmpl", "vision_patch_embed", P0=kname, P1=th-1, P2=th, P3=th)
    if q == "mrope_2d":
        return load_bench_tmpl("bench_vision_collective.cu.tmpl", "vision_mrope_2d", P0=kname, P1=th)
    if q == "spatial_merge":
        return load_bench_tmpl("bench_vision_collective.cu.tmpl", "vision_spatial_merge", P0=kname, P1=th)
    raise ValueError(f"Unsupported vision mode `{q}` for bench harness")

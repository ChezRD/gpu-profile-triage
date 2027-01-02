"""Live parity, fault-injection, and sanitizer bench harnesses for autonomous ring controllers and VRAM MoE stream."""
from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_ring_poll_ctrl(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    th = int(cand["threads"])
    return load_bench_tmpl("bench_ring.cu.tmpl", "ring_poll_ctrl", P0=kname, P1=th)


def _bench_ring_commit_ctrl(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    th = int(cand["threads"])
    return load_bench_tmpl("bench_ring.cu.tmpl", "ring_commit_ctrl", P0=kname, P1=th, P2=kname, P3=th, P4=kname, P5=th, P6=kname, P7=th)


def _bench_moe_vram_ring_stream(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    th = int(cand["threads"])
    w_cta = 32
    return load_bench_tmpl("bench_ring.cu.tmpl", "moe_vram_ring_stream", P0=kname, P1=th, P2=w_cta - 1, P3=w_cta, P4=kname, P5=th, P6=kname, P7=th, P8=w_cta, P9=kname, P10=th, P11=w_cta, P12=kname, P13=th, P14=w_cta, P15=kname, P16=th, P17=w_cta, P18=w_cta - 1, P19=w_cta, P20=kname, P21=th, P22=kname, P23=th, P24=w_cta)

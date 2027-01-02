"""Self-contained CUDA renderer & CPU FP64 references for upgraded skel_trellis_dp.cuh."""
from __future__ import annotations

import math
import struct
from typing import Any

from .codegen_core import resolve_template_dir
from .config_loader import load_quant_catalog_cfg

_ARCH_PRIMS_PATH = resolve_template_dir("kernels", "cuda") / "arch_primitives.cuh"
_TRELLIS_CUH_PATH = resolve_template_dir("kernels", "cuda") / "skel_trellis_dp.cuh"

_FITQ2_MAX_C: dict[int, int] = {0: 3, 1: 3, 2: 15, 3: 30, 4: 45, 5: 60, 6: 255}
_TRELLIS_PRIMS = ("trellis_k0", "trellis_k1", "trellis_q3_u8x4", "trellis_q4_u8x4")


def _extract_prim(src: str, name: str) -> str:
    begin = f"// @prim:begin {name}"
    end = f"// @prim:end {name}"
    i0 = src.find(begin)
    i1 = src.find(end)
    if i0 < 0 or i1 < 0 or i1 <= i0:
        raise ValueError(f"Missing primitive `{name}` in arch_primitives.cuh")
    return src[i0 : i1 + len(end)]


def _extract_section(src: str, name: str) -> str:
    begin = f"// @section:begin {name}"
    end = f"// @section:end {name}"
    i0 = src.find(begin)
    i1 = src.find(end)
    if i0 < 0 or i1 < 0 or i1 <= i0:
        raise ValueError(f"Missing section `{name}` in skel_trellis_dp.cuh")
    return src[i0 : i1 + len(end)]


def load_fitq2_descriptors() -> dict[str, dict[str, Any]]:
    """Load all 18 FITQ 2.0 / FITQ v1 descriptors directly from config/cuda/quant_catalog.toml."""
    cat = load_quant_catalog_cfg()
    raw_specs = cat["fitq2_specs"]
    out: dict[str, dict[str, Any]] = {}
    for name, vals in raw_specs.items():
        fam, vec, bits_l, ksc, wc, wf, fb, sc, dl, c256, unit_hex, bpw = vals
        unit = struct.unpack("<f", struct.pack("<I", int(unit_hex)))[0]
        out[name] = {
            "name": name,
            "fam": int(fam),
            "vec": int(vec),
            "bits_l": int(bits_l),
            "ksc": int(ksc),
            "wc": int(wc),
            "wf": int(wf),
            "fb": int(fb),
            "sc": int(sc),
            "dl": int(dl),
            "c256": int(c256),
            "unit_hex": int(unit_hex),
            "unit": float(unit),
            "bpw": float(bpw),
            "max_c": _FITQ2_MAX_C[int(fam)],
        }
    return out


def _extract_prim_or_block(prims_src: str, name: str) -> str:
    try:
        return _extract_prim(prims_src, name)
    except ValueError:
        idx = prims_src.find(f" {name}(")
        if idx < 0:
            raise
        start = prims_src.rfind("__device__", 0, idx)
        end = prims_src.find("\n}", idx)
        return prims_src[start : end + 2]


def render_trellis_encode_cu(section: str = "all") -> str:
    """Emit a self-contained CUDA TU inlining arch_primitives trellis helpers + skel_trellis_dp.cuh."""
    prims_src = _ARCH_PRIMS_PATH.read_text(encoding="utf-8")
    dp_src = _TRELLIS_CUH_PATH.read_text(encoding="utf-8")
    seen: set[str] = set()
    prim_blocks: list[str] = []
    for p in _TRELLIS_PRIMS:
        blk = _extract_prim_or_block(prims_src, p)
        if blk not in seen:
            seen.add(blk)
            prim_blocks.append(blk)
    if section == "all":
        sec_names = ("trellis_fitq2_beam", "trellis_ols_row_scale", "trellis_bcjr_small_l")
    elif section in ("trellis_fitq2_beam", "trellis_ols_row_scale", "trellis_bcjr_small_l"):
        sec_names = (section,)
    else:
        raise ValueError(f"Unknown trellis encode section `{section}`")
    sec_body = "\n\n".join(_extract_section(dp_src, s) for s in sec_names)
    prim_section = ("\n".join(prim_blocks) + "\n") if "trellis_fitq2_beam" in sec_names else ""
    return (
        "#include <cmath>\n#include <cstdint>\n#include <cuda_fp16.h>\n#include <cuda_runtime.h>\n"
        "namespace gpu_triage_cg {\n"
        f"{prim_section}{sec_body}\n"
        "}  // namespace gpu_triage_cg\n"
    )


def _round_fp16(val: float) -> float:
    return struct.unpack("<e", struct.pack("<e", val))[0]


def compute_ols_row_scale_fp64(
    w_row: list[float],
    q_row: list[float],
    h_diag: list[float] | None = None,
    fallback: float = 1.0,
) -> float:
    """Exact CPU FP64 reference for Hessian-weighted OLS FP16-rounded row_scale refinement."""
    num = 0.0
    den = 0.0
    for j, (wv, qv) in enumerate(zip(w_row, q_row, strict=True)):
        hv = 1.0 if h_diag is None else float(h_diag[j])
        num += float(wv) * float(qv) * hv
        den += float(qv) * float(qv) * hv
    raw_s = (num / den) if den > 0.0 else float(fallback)
    return _round_fp16(raw_s)


def _logsumexp(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def compute_bcjr_posteriors_fp64(
    emit_cost: list[list[float]],
    bits_l: int,
    ksc: int,
    inv_temp: float,
) -> list[list[float]]:
    """Exact CPU FP64 log-domain forward-backward BCJR soft posteriors (L <= 12 fail-closed)."""
    if bits_l < 1 or bits_l > 12 or ksc < 1 or ksc > bits_l or not emit_cost:
        raise ValueError(f"BCJR requires 1 <= ksc <= L <= 12 and n_steps >= 1 (got L={bits_l}, ksc={ksc})")
    n_steps = len(emit_cost)
    n_states = 1 << bits_l
    state_mask = n_states - 1
    n_branch = 1 << ksc
    stride_prev = n_states >> ksc

    alpha = [[0.0] * n_states for _ in range(n_steps + 1)]
    for t in range(n_steps):
        ap = alpha[t]
        ac = alpha[t + 1]
        em = emit_cost[t]
        for s in range(n_states):
            base_p = s >> ksc
            ac[s] = _logsumexp([ap[base_p + p * stride_prev] for p in range(n_branch)]) - inv_temp * em[s]

    beta = [[0.0] * n_states for _ in range(n_steps + 1)]
    for t in range(n_steps - 1, -1, -1):
        bn = beta[t + 1]
        bc = beta[t]
        em = emit_cost[t]
        for s in range(n_states):
            base_n = (s << ksc) & state_mask
            bc[s] = _logsumexp([bn[base_n | sym] - inv_temp * em[base_n | sym] for sym in range(n_branch)])

    post: list[list[float]] = []
    for t in range(n_steps):
        u = [alpha[t + 1][s] + beta[t + 1][s] for s in range(n_states)]
        m = max(u)
        ex = [math.exp(v - m) for v in u]
        z = sum(ex)
        post.append([v / z for v in ex])
    return post

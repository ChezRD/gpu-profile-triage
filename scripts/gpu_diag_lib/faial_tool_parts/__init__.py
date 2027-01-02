"""Modular DRF and Cost evaluators and unbound-dimension `-p` hint helpers for `faial_tool.py`."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_DIM_PARAM_RE = re.compile(
    r"^(?:[mnk]|m_dim|n_dim|k_dim|rows|cols|batch|n_batches|n_tok|n_tokens|"
    r"seq_len|seq_q|seq_kv|ctx_len|kv_len|head_dim|hd|rope_dim|"
    r"n_heads|n_q_heads|n_kv_heads|n_splits|split_k|split_kv|"
    r"max_pages|n_pages|prefix_len|window_size|mask_cut|vocab_size|hidden_size|"
    r"num_experts|top_k|stride\w*|ld\w*)$",
    re.IGNORECASE,
)


def extract_bound_param_names(tool_args: list[str]) -> set[str]:
    """Extract parameter names already bound via `-p name=val` in `tool_args`."""
    bound: set[str] = set()
    i = 0
    while i < len(tool_args):
        tok = tool_args[i]
        if tok == "-p" and i + 1 < len(tool_args):
            bound.add(tool_args[i + 1].split("=", 1)[0].strip())
            i += 2
            continue
        if tok.startswith("-p") and len(tok) > 2:
            bound.add(tok[2:].split("=", 1)[0].strip())
        i += 1
    return bound


def suggest_dim_param_value(vname: str) -> int:
    """Return a realistic non-zero, aligned default value for `-p <vname>=<val>` hints."""
    vl = vname.lower()
    if vl in ("n", "n_dim", "k", "k_dim", "cols", "hidden_size", "vocab_size"):
        return 1024
    if vl in ("m", "m_dim", "rows"):
        return 256
    if vl in ("head_dim", "hd") or vl.startswith(("stride", "ld")):
        return 128
    if vl in ("seq_len", "seq_q", "seq_kv", "ctx_len", "kv_len"):
        return 32
    if vl in ("rope_dim", "prefix_len", "window_size", "mask_cut"):
        return 16
    if vl in ("n_q_heads", "n_heads", "num_experts"):
        return 8
    if vl in ("n_tok", "n_tokens", "max_pages", "n_pages"):
        return 4
    if vl in ("n_kv_heads", "n_batches", "batch", "n_splits", "split_k", "split_kv", "top_k"):
        return 2
    return 128


def build_unbound_dim_params_hint(
    *,
    ast_meta: dict[str, Any] | None,
    tool_args: list[str],
    target: Path,
    block_dim: str | int,
    kernel: str | None,
    stage_label: str,
    reason: str,
) -> tuple[str | None, str | None]:
    """Return `(hint_note, remediation_cmd)` when runtime dimension kernel params were not bound via `-p`."""
    k_params = [str(x) for x in ((ast_meta or {}).get("kernel_params") or [])]
    if not k_params:
        return None, None
    bound = extract_bound_param_names(tool_args)
    unbound = [p for p in k_params if p not in bound and _DIM_PARAM_RE.match(p)]
    if not unbound:
        return None, None
    p_flags = " ".join(f"-p {v}={suggest_dim_param_value(v)}" for v in unbound[:8])
    k_flag = f" --kernel {kernel}" if kernel else ""
    cmd = f"gpu_diag.py faial {target} --mode all -b {block_dim}{k_flag} {p_flags}"
    note = (
        f"UNBOUND_DIM_PARAMS_HINT: {stage_label} failed while runtime dimension param(s) "
        f"{', '.join(unbound[:8])} were unbound via `-p` ({reason}). Re-run: `{cmd}`"
    )
    return note, cmd

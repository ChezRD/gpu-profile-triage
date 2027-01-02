"""Fusion bundle disk emitter (`emit_fusion_bundle`) and pipeline graph bridge."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .planner import plan_fusion_bundle
from .traits_and_codecs import DEFAULT_MODEL_TRAITS


def emit_fusion_bundle(
    *,
    out_dir: Path,
    sm: str | None = None,
    rung: str | None = None,
    fusion_level: str = "L1",
    model_traits: str | dict[str, str] | None = None,
    weight_quants: str | list[str] | tuple[str, ...] | None = None,
    sm_count: int | None = None,
    l2_mb: float | None = None,
    batch_size: int = 1,
    include_training: bool = False,
    include_vision: bool = False,
    include_collective: bool = False,
    include_requant: bool = False,
    profile: str | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Generate all kernels in a fusion bundle plus `bundle_manifest.json`."""
    from ..codegen_tool import run_codegen

    bplan = plan_fusion_bundle(
        sm=sm,
        rung=rung,
        fusion_level=fusion_level,
        model_traits=model_traits,
        weight_quants=weight_quants,
        sm_count=sm_count,
        l2_mb=l2_mb,
        batch_size=batch_size,
        include_training=include_training,
        include_vision=include_vision,
        include_collective=include_collective,
        include_requant=include_requant,
        profile=profile,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    emitted: list[dict[str, Any]] = []
    all_passed = True
    for spec in bplan["kernels"]:
        role = str(spec["role"])
        k_path = out_dir / f"{role}.cu"
        cg_kw: dict[str, Any] = {
            "op": spec["op"],
            "sm": spec["sm"],
            "sm_count": sm_count,
            "l2_mb": l2_mb,
            "batch_size": batch_size,
            "out_path": k_path,
            "standalone": True,
            "verify": verify,
        }
        for key in ("quant", "epilogue", "out_epilogue", "io_dtype", "kv_pack", "page_tokens", "scale_fmt", "fast_exp", "split_kv", "split_k", "head_dim", "k_dim"):
            if key in spec:
                cg_kw[key] = spec[key]
        res = run_codegen(**cg_kw)
        all_passed = all_passed and bool(res.get("passed"))
        emitted.append({
            "role": role,
            "op": spec["op"],
            "kernel_name": res.get("kernel_name"),
            "path": str(k_path),
            "passed": bool(res.get("passed")),
        })

    manifest = {
        "kind": "codegen_bundle",
        "passed": all_passed,
        "sm": bplan["sm"],
        "rung": bplan["rung"],
        "fusion_level": bplan["fusion_level"],
        "profile": bplan.get("profile"),
        "model_traits": bplan["model_traits"],
        "kv_layer_policy": bplan.get("kv_layer_policy"),
        "autonomy": bplan["autonomy"],
        "warnings": bplan["warnings"],
        "notes": bplan["notes"],
        "out_dir": str(out_dir),
        "kernel_count": len(emitted),
        "kernels": emitted,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


from ..codegen_bundle_graph import (  # noqa: E402, F401
    _base_compatible,
    _param_map_for_role,
    _ptr_base,
)
from ..codegen_bundle_graph import build_pipeline_graph as _build_pipeline_graph_impl  # noqa: E402


def build_pipeline_graph(
    *,
    roles_spec: dict[str, dict[str, Any]],
    model_traits: dict[str, str] | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Delegate pipeline graph construction to `codegen_bundle_graph.py` with `DEFAULT_MODEL_TRAITS`."""
    return _build_pipeline_graph_impl(
        roles_spec=roles_spec,
        model_traits=model_traits,
        profile=profile,
        default_traits=DEFAULT_MODEL_TRAITS,
    )

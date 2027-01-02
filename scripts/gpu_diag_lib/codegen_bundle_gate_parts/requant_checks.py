"""Fail-closed requantization profile contract gates for `bundle-verify`."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..codegen_requant_cli import classify_requant_edge
from ..config_loader import load_abi_schema_cfg, load_codecs_cfg

_UNEXPANDED_TMPL_RE = re.compile(r"@@[A-Z0-9_]+@@")
_REQUANT_TEMPLATE_FILES: tuple[str, ...] = (
    "common/cg_requant_abi.h",
    "common/cg_requant_table.c",
    "common/cg_requant_plan.c",
    "common/cg_requant_exec.c",
)


def _resolve_codec_entry(codecs_cfg: dict[str, Any], raw: str | int) -> tuple[str, dict[str, Any]] | None:
    wc = codecs_cfg.get("weight_codecs") or {}
    if isinstance(raw, int) or (isinstance(raw, str) and raw.isdigit()):
        target_id = int(raw)
        for cname, meta in wc.items():
            if int(meta["codec_id"]) == target_id:
                return str(cname), meta
        return None
    cname = str(raw)
    meta = wc.get(cname)
    if not isinstance(meta, dict):
        return None
    return cname, meta


def _parse_flag(spec: dict[str, Any], key: str, rflags: int, bit: int) -> bool:
    if key in spec and spec[key] is not None:
        return bool(spec[key])
    return bool(rflags & bit)


def _has_hessian_source(spec: dict[str, Any]) -> bool:
    if bool(spec.get("has_hessian")):
        return True
    if spec.get("hessian_path"):
        return True
    return int(spec.get("hessian_ptr") or 0) != 0


def _pick_codec_raw(spec: dict[str, Any], name_key: str, id_key: str) -> str | int | None:
    if name_key in spec and spec[name_key] is not None and str(spec[name_key]) != "":
        return spec[name_key]
    if id_key in spec and spec[id_key] is not None and str(spec[id_key]) != "":
        return spec[id_key]
    return None


def _has_edge_codec_keys(obj: dict[str, Any]) -> bool:
    return (
        ("src_codec" in obj or "src_codec_id" in obj)
        and ("dst_codec" in obj or "dst_codec_id" in obj)
    )


def validate_requant_edge_spec(
    spec: dict[str, Any],
    *,
    codecs_cfg: dict[str, Any] | None = None,
    schema: dict[str, Any] | None = None,
) -> list[tuple[str, str]]:
    """Validate one requantization edge descriptor strictly against SSoT TOML tables."""
    if not isinstance(spec, dict):
        return [("BUNDLE_REQUANT_INVALID_SPEC", f"Requant edge entry must be a dict, got {type(spec).__name__}.")]
    cfg = load_codecs_cfg() if codecs_cfg is None else codecs_cfg
    sch = load_abi_schema_cfg() if schema is None else schema
    rf = {str(k): int(v) for k, v in sch["constants"]["requant_flag"].items()}

    src_raw = _pick_codec_raw(spec, "src_codec", "src_codec_id")
    dst_raw = _pick_codec_raw(spec, "dst_codec", "dst_codec_id")
    if src_raw is None or dst_raw is None:
        return [("BUNDLE_REQUANT_INVALID_SPEC", "Requant edge missing required `src_codec`/`src_codec_id` or `dst_codec`/`dst_codec_id`.")]

    try:
        edge = classify_requant_edge(
            src_raw,
            dst_raw,
            src_basis=spec.get("src_basis"),
            dst_basis=spec.get("dst_basis"),
            src_layout=spec.get("src_layout", "DEFAULT"),
            dst_layout=spec.get("dst_layout", "DEFAULT"),
            svd_rank=int(spec.get("svd_rank") or 0),
        )
    except ValueError as exc:
        return [("BUNDLE_REQUANT_INVALID_SPEC", str(exc))]

    has_explicit_flags = spec.get("requant_flags") is not None
    rflags = int(spec.get("requant_flags") or 0)
    allow_lossy = _parse_flag(spec, "allow_lossy", rflags, rf["ALLOW_LOSSY"])
    allow_upquant = _parse_flag(spec, "allow_upquant", rflags, rf["ALLOW_UPQUANT"])
    data_free = _parse_flag(spec, "data_free", rflags, rf["DATA_FREE_NO_HESSIAN"])
    auto_escalate = _parse_flag(spec, "auto_escalate", rflags, rf["AUTO_ESCALATE"])
    routed_expert = _parse_flag(spec, "routed_expert", rflags, rf["ROUTED_EXPERT"])
    use_gsq = _parse_flag(spec, "use_gsq", rflags, rf["USE_GSQ"])
    has_hessian = _has_hessian_source(spec)

    src_name = str(edge["src_codec"])
    dst_name = str(edge["dst_codec"])
    dst_meta = cfg["weight_codecs"][dst_name]
    edge_class = str(edge["edge_class"])
    flag_names = set(edge["edge_flag_names"])
    issues: list[tuple[str, str]] = []

    if edge["needs_hessian"] == 1 and not has_hessian and not data_free:
        issues.append((
            "BUNDLE_REQUANT_HESSIAN_REQUIRED",
            (f"`{src_name} -> {dst_name}` requires Hessian (`CG_ERR_HESSIAN_REQUIRED`); "
            "provide `has_hessian=true` or explicit `data_free=true`."),
        ))

    if (edge_class == "LOSSY_TRANSCODE" or (edge_class not in ("SAFE_DOWNQUANT", "NEAR_LOSSLESS_REPACK") and "GROUP_COARSEN_LOSSY" in flag_names)) and not allow_lossy:
        issues.append((
            "BUNDLE_REQUANT_LOSSY_FORBIDDEN",
            (f"`{src_name} -> {dst_name}` ({edge_class}, flags={sorted(flag_names)}) "
            "is forbidden without `allow_lossy=true` (`CG_ERR_LOSSY_REQUANT_FORBIDDEN`)."),
        ))

    if edge_class == "REDUNDANT_UPQUANT" and not allow_upquant:
        issues.append((
            "BUNDLE_REQUANT_UPQUANT_FORBIDDEN",
            (f"`{src_name} -> {dst_name}` is REDUNDANT_UPQUANT without `allow_upquant=true` "
            "(`CG_ERR_UPQUANT_FORBIDDEN`)."),
        ))

    if auto_escalate:
        esc_raw = _pick_codec_raw(spec, "escalate_codec", "escalate_codec_id")
        if esc_raw is None:
            issues.append((
                "BUNDLE_REQUANT_ESCALATION_CYCLE",
                f"`{src_name} -> {dst_name}` enables `auto_escalate=true` with missing `escalate_codec`.",
            ))
        else:
            esc_entry = _resolve_codec_entry(cfg, esc_raw)
            if esc_entry is None:
                issues.append((
                    "BUNDLE_REQUANT_ESCALATION_CYCLE",
                    f"`{src_name} -> {dst_name}` specifies unknown `escalate_codec={esc_raw!r}`.",
                ))
            else:
                esc_name, esc_meta = esc_entry
                dst_bpw = int(dst_meta["bpw_x1000"])
                esc_bpw = int(esc_meta["bpw_x1000"])
                if esc_name == dst_name:
                    issues.append((
                        "BUNDLE_REQUANT_ESCALATION_CYCLE",
                        f"Auto-escalation self-loop on `{dst_name} -> {esc_name}`.",
                    ))
                elif esc_bpw <= dst_bpw:
                    issues.append((
                        "BUNDLE_REQUANT_ESCALATION_CYCLE",
                        (f"Auto-escalation `{dst_name} ({dst_bpw}) -> {esc_name} ({esc_bpw})` "
                        "does not strictly increase `bpw_x1000`."),
                    ))

    if (
        src_name == dst_name
        and edge["src_basis"] == edge["dst_basis"]
        and edge["src_layout"] == edge["dst_layout"]
        and bool(dst_meta.get("is_asymmetric", False))
        and not allow_lossy
    ):
        preserve_explicit_false = ("preserve_scale_zp" in spec and spec["preserve_scale_zp"] is False)
        bypassed = bool(spec.get("idempotent_copy_bypassed"))
        missing_flag = has_explicit_flags and ("preserve_scale_zp" not in spec) and not (rflags & rf["PRESERVE_SCALE_ZP"])
        if preserve_explicit_false or bypassed or missing_flag:
            issues.append((
                "BUNDLE_REQUANT_ASYM_IDEMPOTENCY_TAMPER",
                (f"Asymmetric self-requant `{src_name} -> {dst_name}` disables `preserve_scale_zp` "
                "or bypasses idempotent copy without `allow_lossy=true`."),
            ))

    dxxt_ptr = int(spec.get("dxxt_ptr") or 0)
    has_dxxt = bool(spec.get("has_dxxt"))
    gptaq_alpha = float(spec.get("gptaq_alpha") or 0.0)
    if routed_expert and (dxxt_ptr != 0 or has_dxxt or gptaq_alpha > 0.0):
        issues.append((
            "BUNDLE_REQUANT_ROUTED_EXPERT_DXXT",
            (f"ROUTED_EXPERT edge `{src_name} -> {dst_name}` must keep `dxxt_ptr == 0` and "
            f"`gptaq_alpha == 0.0` (got dxxt_ptr={dxxt_ptr}, has_dxxt={has_dxxt}, gptaq_alpha={gptaq_alpha})."),
        ))

    if use_gsq:
        cal_tokens = int(spec.get("cal_tokens") or 0)
        k_cols = int(spec.get("k_cols") or 0)
        if cal_tokens <= k_cols:
            issues.append((
                "BUNDLE_REQUANT_GSQ_RANK_DEFICIENT",
                (f"GSQ edge `{src_name} -> {dst_name}` requires `cal_tokens > k_cols` "
                f"(got cal_tokens={cal_tokens}, k_cols={k_cols})."),
            ))

    bcjr_iters = int(spec.get("bcjr_iters") or 0)
    trellis_l = int(spec.get("trellis_l") or 0)
    if bcjr_iters > 0 and trellis_l > 12:
        issues.append((
            "BUNDLE_REQUANT_BCJR_L_EXCEEDED",
            (f"BCJR edge `{src_name} -> {dst_name}` requires `trellis_l <= 12` "
            f"(got bcjr_iters={bcjr_iters}, trellis_l={trellis_l})."),
        ))

    return issues


def _collect_manifest_requant_edges(manifest: dict[str, Any], fail_fn: Any) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    if "requant_profile" in manifest and manifest["requant_profile"] is not None:
        prof = manifest["requant_profile"]
        if not isinstance(prof, dict):
            fail_fn(
                "BUNDLE_REQUANT_INVALID_SPEC",
                f"Manifest `requant_profile` must be a dict, got {type(prof).__name__}.",
            )
        elif "edges" in prof and prof["edges"] is not None:
            prof_edges = prof["edges"]
            if not isinstance(prof_edges, list):
                fail_fn(
                    "BUNDLE_REQUANT_INVALID_SPEC",
                    f"Manifest `requant_profile.edges` must be a list, got {type(prof_edges).__name__}.",
                )
            else:
                edges.extend(prof_edges)
        elif _has_edge_codec_keys(prof):
            edges.append(prof)
    for key in ("requant_edges", "requant_specs"):
        if key not in manifest or manifest[key] is None:
            continue
        raw = manifest[key]
        if isinstance(raw, list):
            edges.extend(raw)
        elif isinstance(raw, dict):
            if _has_edge_codec_keys(raw):
                edges.append(raw)
            else:
                for sub_k, sub_v in raw.items():
                    if not isinstance(sub_v, dict):
                        fail_fn(
                            "BUNDLE_REQUANT_INVALID_SPEC",
                            f"Manifest `{key}.{sub_k}` must be a dict, got {type(sub_v).__name__}.",
                        )
                    else:
                        edges.append(sub_v)
        else:
            fail_fn(
                "BUNDLE_REQUANT_INVALID_SPEC",
                f"Manifest `{key}` must be a list or dict, got {type(raw).__name__}.",
            )
    return edges


def _detect_escalation_cycles(
    edges: list[dict[str, Any]],
    codecs_cfg: dict[str, Any],
    schema: dict[str, Any],
    fail_fn: Any,
) -> None:
    rf = {str(k): int(v) for k, v in schema["constants"]["requant_flag"].items()}
    graph: dict[str, set[str]] = {}
    for spec in edges:
        if not isinstance(spec, dict):
            continue
        rflags = int(spec.get("requant_flags") or 0)
        if not _parse_flag(spec, "auto_escalate", rflags, rf["AUTO_ESCALATE"]):
            continue
        dst_raw = _pick_codec_raw(spec, "dst_codec", "dst_codec_id")
        esc_raw = _pick_codec_raw(spec, "escalate_codec", "escalate_codec_id")
        if dst_raw is None or esc_raw is None:
            continue
        dst_entry = _resolve_codec_entry(codecs_cfg, dst_raw)
        esc_entry = _resolve_codec_entry(codecs_cfg, esc_raw)
        if dst_entry is None or esc_entry is None:
            continue
        dst_name = dst_entry[0]
        esc_name = esc_entry[0]
        if dst_name == esc_name:
            continue
        graph.setdefault(dst_name, set()).add(esc_name)

    state: dict[str, int] = {}
    stack: list[str] = []
    reported: set[tuple[str, ...]] = set()

    def _dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            st = state.get(nxt, 0)
            if st == 1:
                idx = stack.index(nxt)
                cyc = (*stack[idx:], nxt)
                if cyc not in reported:
                    reported.add(cyc)
                    fail_fn(
                        "BUNDLE_REQUANT_ESCALATION_CYCLE",
                        f"Multi-hop auto-escalation cycle detected: `{' -> '.join(cyc)}`.",
                    )
            elif st == 0:
                _dfs(nxt)
        stack.pop()
        state[node] = 2

    for start in sorted(graph):
        if state.get(start, 0) == 0:
            _dfs(start)


def _check_requant_profile_contracts(
    bdir: Path,
    manifest: dict[str, Any],
    fail_fn: Any,
) -> None:
    """Enforce requant template-expansion and edge/cycle contracts when present in a bundle."""
    for rel in _REQUANT_TEMPLATE_FILES:
        fp = bdir / rel
        if not fp.is_file():
            continue
        leaks = sorted(set(_UNEXPANDED_TMPL_RE.findall(fp.read_text(encoding="utf-8", errors="replace"))))
        if leaks:
            fail_fn(
                "BUNDLE_UNEXPANDED_TEMPLATE",
                f"`{rel}` contains unexpanded template token(s): {', '.join(leaks[:8])}.",
            )

    edges = _collect_manifest_requant_edges(manifest, fail_fn)
    if not edges:
        return
    codecs_cfg = load_codecs_cfg()
    schema = load_abi_schema_cfg()
    for spec in edges:
        for code, msg in validate_requant_edge_spec(spec, codecs_cfg=codecs_cfg, schema=schema):
            fail_fn(code, msg)
    _detect_escalation_cycles(edges, codecs_cfg, schema, fail_fn)

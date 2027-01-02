"""Pipeline graph, KV/Hadamard, edge compatibility, and profile checks for `codegen_bundle_gate`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..codegen_codec_registry import BUNDLE_PROFILE_REQUIREMENTS, KV_CODEC_REGISTRY
from ..config_loader import load_pipeline_graph_cfg

_GC_CFG = load_pipeline_graph_cfg()["graph_checks"]
_READONLY_RUNG_INPUT_PARAMS = frozenset(str(x) for x in _GC_CFG["readonly_rung_input_params"])
_AUX_ORPHAN_ROLES_EXEMPT = frozenset(str(x) for x in _GC_CFG["aux_orphan_roles_exempt"])
_L2_CTRL_PRODUCERS = frozenset(str(x) for x in _GC_CFG["l2_ctrl_producers"])

_EDGE_PTR_FAMILIES: tuple[tuple[str, frozenset[str]], ...] = tuple(
    (str(fam["name"]), frozenset(str(t) for t in fam["types"]))
    for fam in _GC_CFG["edge_ptr_families"]
)

_FP8_NAME_TOKENS: tuple[str, ...] = tuple(str(x) for x in _GC_CFG["fp8_name_tokens"])
_INT_ACT_CONSUMER_PARAMS = frozenset(str(x) for x in _GC_CFG["int_act_consumer_params"])
_ALIGNED_256B_TENSORS = frozenset(str(x) for x in _GC_CFG["aligned_256b_tensors"])
_PTR_BASE_ALIGN: dict[str, int] = {str(k): int(v) for k, v in _GC_CFG["ptr_base_align"].items()}


def _is_orphan_exempt_role(role: str) -> bool:
    return role.startswith("rung_isa_") or role in _AUX_ORPHAN_ROLES_EXEMPT


def _is_disconnected_exempt_role(role: str, roles_spec: dict[str, Any], eff_profile: str) -> bool:
    if eff_profile == "repack" or _is_orphan_exempt_role(role):
        return True
    # `l2_graph_while` is a standalone conditional-loop controller when no token/count producer exists.
    return role == "l2_graph_while" and not (set(roles_spec) & _L2_CTRL_PRODUCERS)


def _check_readonly_rung_input_const(
    roles_spec: dict[str, dict[str, Any]],
    fail_fn: Any,
) -> None:
    """Fail closed if read-only input pointers on `rung_isa_*` / `proj_s8` omit `const`."""
    for rname, rs in sorted(roles_spec.items()):
        if not isinstance(rs, dict):
            continue
        if not (rname == "proj_s8" or rname.startswith("rung_isa_")):
            continue
        for p in rs.get("c_abi_params") or []:
            if not isinstance(p, dict):
                continue
            pname = str(p.get("name") or "")
            if pname in _READONLY_RUNG_INPUT_PARAMS and int(p.get("ptr_depth") or 0) > 0:
                c_ty = str(p.get("c_type") or "")
                if not bool(p.get("is_const")) or not c_ty.startswith("const "):
                    fail_fn(
                        "BUNDLE_INPUT_PTR_NONCONST",
                        f"Role `{rname}` read-only input pointer `{pname}` (`{c_ty}`) must be `const`-qualified.",
                    )


def _edge_ptr_base(param: dict[str, Any]) -> str:
    return str(param.get("c_type") or "").removeprefix("const ").rstrip("*").strip()


def _edge_ptr_family(base: str) -> str:
    for fam, names in _EDGE_PTR_FAMILIES:
        if base in names:
            return fam
    return f"other:{base}"


def _edge_ptr_align(param: dict[str, Any]) -> int:
    raw = int(param.get("align") or 0)
    if raw > 0:
        return raw
    return _PTR_BASE_ALIGN.get(_edge_ptr_base(param), 0)


def _is_scale_param(name: str) -> bool:
    return "scale" in name or name.startswith(("sfa_", "sfb_")) or name in ("sfa", "sfb")


def _check_edge_compat_and_align(
    fr: str,
    fp: str,
    f_p: dict[str, Any],
    tr: str,
    tp: str,
    t_p: dict[str, Any],
    tname: str,
    fail_fn: Any,
) -> bool:
    """Fail-closed semantic dtype compatibility and vector-pointer alignment check for one pointer edge."""
    fp_l = fp.lower()
    tp_l = tp.lower()
    f_scale = _is_scale_param(fp_l)
    t_scale = _is_scale_param(tp_l)
    ok = True
    if f_scale != t_scale:
        fail_fn(
            "BUNDLE_EDGE_DTYPE_COMPAT",
            f"Edge {fr}.{fp} -> {tr}.{tp} mixes scale and non-scale data pointer on `{tname}`.",
        )
        ok = False
    f_fp8 = any(tok in fp_l for tok in _FP8_NAME_TOKENS)
    t_fp8 = any(tok in tp_l for tok in _FP8_NAME_TOKENS)
    if f_fp8 and not f_scale and (tp_l in _INT_ACT_CONSUMER_PARAMS or (not t_fp8 and not t_scale)):
        fail_fn(
            "BUNDLE_EDGE_DTYPE_COMPAT",
            f"Edge {fr}.{fp} (FP8) -> {tr}.{tp} (non-FP8) format mismatch on `{tname}`.",
        )
        ok = False
    f_fp4 = "fp4" in fp_l
    t_fp4 = "fp4" in tp_l
    if f_fp4 and not f_scale and not t_fp4:
        fail_fn(
            "BUNDLE_EDGE_DTYPE_COMPAT",
            f"Edge {fr}.{fp} (FP4) -> {tr}.{tp} (non-FP4) format mismatch on `{tname}`.",
        )
        ok = False
    f_align = _edge_ptr_align(f_p)
    t_align = _edge_ptr_align(t_p)
    if t_align >= 16 and 0 < f_align < 16 and (f_align < 4 or tname not in _ALIGNED_256B_TENSORS):
        fail_fn(
            "BUNDLE_EDGE_ALIGN_CHECK",
            f"Edge {fr}.{fp} (`{f_p.get('c_type')}`, align={f_align}) -> "
            f"{tr}.{tp} (`{t_p.get('c_type')}`, align={t_align}) violates vector alignment on `{tname}`.",
        )
        ok = False
    return ok


def _role_param_map(role_meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(p.get("name")): p
        for p in (role_meta.get("c_abi_params") or [])
        if isinstance(p, dict) and p.get("name")
    }


def _check_bundle_edge_contracts(
    manifest: dict[str, Any],
    roles_spec: dict[str, dict[str, Any]],
    *,
    strict: bool,
    eff_profile: str | None = None,
    fail_fn: Any,
) -> None:
    """Fail-closed check for KV `page_tokens`/`block_tables` parity and `pipeline_graph.edges` ABI compatibility."""
    kv_paged_roles: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    has_kv_prod = False
    has_kv_cons = False
    for rname, rs in roles_spec.items():
        if not isinstance(rs, dict):
            continue
        kvc = rs.get("kv_contract")
        if not isinstance(kvc, dict):
            continue
        rk = str(kvc.get("role_kind") or "")
        if rk == "producer":
            has_kv_prod = True
        elif rk == "consumer":
            has_kv_cons = True
        if str(kvc.get("codec_id") or "") == "bmma_1b" or str(rs.get("mode") or "") in ("retrieve_2stage", "dsa_indexer"):
            continue
        if str(kvc.get("kv_pack") or "") == "paged_4k":
            pmap = _role_param_map(rs)
            kv_paged_roles.append((rname, kvc, pmap))
            if rk in ("producer", "consumer") and ("block_tables" not in pmap or "max_pages" not in pmap):
                fail_fn(
                    "BUNDLE_EDGE_CONTRACT_MISMATCH",
                    f"Role `{rname}` uses `paged_4k` but lacks `block_tables` / `max_pages` in `c_abi_params`.",
                )

    if len(kv_paged_roles) >= 2:
        r0_name, r0_kv, _ = kv_paged_roles[0]
        r0_ptok = r0_kv.get("page_tokens")
        for ri_name, ri_kv, _ in kv_paged_roles[1:]:
            ri_ptok = ri_kv.get("page_tokens")
            if r0_ptok is not None and ri_ptok is not None and int(r0_ptok) != int(ri_ptok):
                fail_fn(
                    "BUNDLE_EDGE_CONTRACT_MISMATCH",
                    f"`paged_4k` roles `{r0_name}` (`page_tokens={r0_ptok}`) and `{ri_name}` "
                    f"(`page_tokens={ri_ptok}`) disagree on `page_tokens`.",
                )

    pgraph = manifest.get("pipeline_graph")
    if pgraph is None:
        if strict and has_kv_prod and has_kv_cons:
            fail_fn(
                "BUNDLE_EDGE_CONTRACT_MISMATCH",
                "Manifest missing `pipeline_graph` under `--strict` despite KV producer+consumer roles.",
            )
        return
    if not isinstance(pgraph, dict):
        fail_fn("BUNDLE_EDGE_CONTRACT_MISMATCH", "`pipeline_graph` must be a JSON object.")
        return
    tensors = pgraph.get("tensors")
    steps = pgraph.get("steps")
    edges = pgraph.get("edges")
    if not isinstance(tensors, dict) or not isinstance(steps, dict) or not isinstance(edges, list):
        fail_fn("BUNDLE_EDGE_CONTRACT_MISMATCH", "`pipeline_graph` requires `tensors` (dict), `steps` (dict), and `edges` (list).")
        return

    seen_edges: set[tuple[str, str, str, str, str, str]] = set()
    incoming_by_role_param: set[tuple[str, str]] = set()
    edge_roles: set[str] = set()
    for idx, edge in enumerate(edges):
        if not isinstance(edge, dict):
            fail_fn("BUNDLE_EDGE_CONTRACT_MISMATCH", f"`pipeline_graph.edges[{idx}]` must be an object.")
            continue
        mode = str(edge.get("mode") or "")
        fr = str(edge.get("from_role") or "")
        fp = str(edge.get("from_param") or "")
        tr = str(edge.get("to_role") or "")
        tp = str(edge.get("to_param") or "")
        tname = str(edge.get("tensor") or "")
        edge_key = (mode, fr, fp, tr, tp, tname)
        if edge_key in seen_edges:
            fail_fn(
                "BUNDLE_DUPLICATE_EDGE",
                f"Duplicate edge `{mode}`: {fr}.{fp} -> {tr}.{tp} (`{tname}`).",
            )
            continue
        seen_edges.add(edge_key)
        if tname not in tensors:
            fail_fn("BUNDLE_EDGE_CONTRACT_MISMATCH", f"Edge {fr}.{fp} -> {tr}.{tp} references unknown tensor `{tname}`.")
            continue
        if fr not in roles_spec or tr not in roles_spec:
            fail_fn("BUNDLE_EDGE_CONTRACT_MISMATCH", f"Edge {fr}.{fp} -> {tr}.{tp} references unknown role.")
            continue
        f_rs = roles_spec[fr]
        t_rs = roles_spec[tr]
        f_pmap = _role_param_map(f_rs)
        t_pmap = _role_param_map(t_rs)
        if fp not in f_pmap or tp not in t_pmap:
            fail_fn("BUNDLE_EDGE_CONTRACT_MISMATCH", f"Edge {fr}.{fp} -> {tr}.{tp} references missing param in `c_abi_params`.")
            continue
        f_p = f_pmap[fp]
        t_p = t_pmap[tp]
        edge_roles.add(fr)
        edge_roles.add(tr)
        if bool(f_p.get("is_const")) or str(f_p.get("c_type") or "").startswith("const "):
            fail_fn(
                "BUNDLE_EDGE_CONST_PRODUCER",
                f"Edge {fr}.{fp} -> {tr}.{tp} (`{tname}`) uses `const`-qualified source parameter `{f_p.get('c_type')}`.",
            )
            continue
        if fr.startswith("attn_") and tp == "logits":
            fail_fn(
                "BUNDLE_EDGE_SEMANTIC_MISMATCH",
                f"Edge {fr}.{fp} -> {tr}.{tp} (`{tname}`) illegally routes attention output directly into `logits`.",
            )
            continue
        if (fr == "ue8m7_to_row" or fp == "y_q_u32") and any(tok in tp.lower() for tok in _FP8_NAME_TOKENS):
            fail_fn(
                "BUNDLE_EDGE_SEMANTIC_MISMATCH",
                f"Edge {fr}.{fp} -> {tr}.{tp} (`{tname}`) illegally routes INT8 output into FP8 parameter `{tp}`.",
            )
            continue
        f_pd = int(f_p.get("ptr_depth") or 0)
        t_pd = int(t_p.get("ptr_depth") or 0)
        if f_pd != t_pd:
            fail_fn(
                "BUNDLE_EDGE_CONTRACT_MISMATCH",
                f"Edge {fr}.{fp} (`{f_p.get('c_type')}`) -> {tr}.{tp} (`{t_p.get('c_type')}`) ptr_depth mismatch.",
            )
            continue
        if f_pd > 0:
            compat_ok = _check_edge_compat_and_align(fr, fp, f_p, tr, tp, t_p, tname, fail_fn)
            fb = _edge_ptr_base(f_p)
            tb = _edge_ptr_base(t_p)
            ffam = _edge_ptr_family(fb)
            tfam = _edge_ptr_family(tb)
            f_kv = f_rs.get("kv_contract") if isinstance(f_rs.get("kv_contract"), dict) else {}
            t_kv = t_rs.get("kv_contract") if isinstance(t_rs.get("kv_contract"), dict) else {}
            if tname in ("kv_pages", "block_tables", "kv_k_b1") or "scales" in fp or "scales" in tp or "_sc_" in tp:
                if fb != tb:
                    void_scale_ok = (
                        (ffam == "raw_void" or tfam == "raw_void")
                        and ("scales" in fp or "scales" in tp)
                        and bool(f_kv.get("scale_fmt"))
                        and f_kv.get("scale_fmt") == t_kv.get("scale_fmt")
                    )
                    if not void_scale_ok:
                        fail_fn(
                            "BUNDLE_EDGE_CONTRACT_MISMATCH",
                            f"Edge {fr}.{fp} (`{f_p.get('c_type')}`) -> {tr}.{tp} (`{t_p.get('c_type')}`) exact dtype mismatch on `{tname}`.",
                        )
                        continue
            elif ffam != tfam:
                fail_fn(
                    "BUNDLE_EDGE_CONTRACT_MISMATCH",
                    f"Edge {fr}.{fp} (`{f_p.get('c_type')}`, {ffam}) -> {tr}.{tp} (`{t_p.get('c_type')}`, {tfam}) dtype mismatch on `{tname}`.",
                )
                continue
            if not compat_ok:
                continue
        if tname in ("kv_pages", "block_tables") and isinstance(f_rs.get("kv_contract"), dict) and isinstance(t_rs.get("kv_contract"), dict):
            f_kv = f_rs["kv_contract"]
            t_kv = t_rs["kv_contract"]
            if str(f_kv.get("kv_pack") or "") != str(t_kv.get("kv_pack") or ""):
                fail_fn(
                    "BUNDLE_EDGE_CONTRACT_MISMATCH",
                    f"Edge {fr}.{fp} -> {tr}.{tp} `kv_pack` mismatch (`{f_kv.get('kv_pack')}` vs `{t_kv.get('kv_pack')}`).",
                )
            if f_kv.get("page_tokens") != t_kv.get("page_tokens"):
                fail_fn(
                    "BUNDLE_EDGE_CONTRACT_MISMATCH",
                    f"Edge {fr}.{fp} -> {tr}.{tp} `page_tokens` mismatch (`{f_kv.get('page_tokens')}` vs `{t_kv.get('page_tokens')}`).",
                )
            if str(f_kv.get("scale_fmt") or "") != str(t_kv.get("scale_fmt") or ""):
                fail_fn(
                    "BUNDLE_EDGE_CONTRACT_MISMATCH",
                    f"Edge {fr}.{fp} -> {tr}.{tp} `scale_fmt` mismatch (`{f_kv.get('scale_fmt')}` vs `{t_kv.get('scale_fmt')}`).",
                )
            if str(f_kv.get("kv_pack") or "") == "paged_4k" and (
                ("block_tables" not in f_pmap and not (fr == "retrieve_2stage" and fp == "out_page_ids"))
                or "block_tables" not in t_pmap
            ):
                fail_fn(
                    "BUNDLE_EDGE_CONTRACT_MISMATCH",
                    f"Edge {fr}.{fp} -> {tr}.{tp} uses `paged_4k` without `block_tables` on both endpoints.",
                )
                continue
        incoming_by_role_param.add((tr, tp))

    # Critical producer-edge closure checks (fail-closed on dangling consumer inputs).
    if isinstance(roles_spec.get("attn_decode"), dict):
        ad_rs = roles_spec["attn_decode"]
        ad_pmap = _role_param_map(ad_rs)
        if "norm_qk_rope_q" in roles_spec:
            for pname in ("q_q", "q_scales_ue8m7"):
                if pname in ad_pmap and ("attn_decode", pname) not in incoming_by_role_param:
                    fail_fn(
                        "BUNDLE_EDGE_MISSING_PRODUCER",
                        f"`attn_decode.{pname}` has no incoming producer edge while `norm_qk_rope_q` is present.",
                    )
        ad_kv = ad_rs.get("kv_contract")
        if (
            "norm_qk_rope_kv" in roles_spec
            and isinstance(ad_kv, dict)
            and str(ad_kv.get("kv_pack") or "") == "paged_4k"
            and str(ad_kv.get("codec_id") or "") != "bmma_1b"
        ):
            for pname in ("kv_pages",):
                if pname in ad_pmap and ("attn_decode", pname) not in incoming_by_role_param:
                    fail_fn(
                        "BUNDLE_EDGE_MISSING_PRODUCER",
                        f"`attn_decode.{pname}` has no incoming producer edge for `paged_4k` KV while `norm_qk_rope_kv` is present.",
                    )
    if "l2_gate_up_act" in roles_spec and isinstance(roles_spec.get("l2_down_resadd_norm"), dict):
        l2_pmap = _role_param_map(roles_spec["l2_down_resadd_norm"])
        req_l2 = ("x_q", "x_scales") if "x_scales" in l2_pmap else ("x_q",)
        for pname in req_l2:
            if ("l2_down_resadd_norm", pname) not in incoming_by_role_param:
                fail_fn(
                    "BUNDLE_EDGE_MISSING_PRODUCER",
                    f"`l2_down_resadd_norm.{pname}` has no incoming producer edge while `l2_gate_up_act` is present.",
                )

    step_roles: set[str] = set()
    for phase, plist in steps.items():
        if not isinstance(plist, list):
            fail_fn("BUNDLE_PIPELINE_STEP_INVALID", f"`pipeline_graph.steps.{phase}` must be a list.")
            continue
        for idx, step in enumerate(plist):
            if not isinstance(step, dict):
                fail_fn("BUNDLE_PIPELINE_STEP_INVALID", f"`pipeline_graph.steps.{phase}[{idx}]` must be an object.")
                continue
            srole = str(step.get("role") or "")
            if srole not in roles_spec or not isinstance(roles_spec.get(srole), dict):
                fail_fn(
                    "BUNDLE_PIPELINE_STEP_INVALID",
                    f"`pipeline_graph.steps.{phase}[{idx}]` references unknown role `{srole}`.",
                )
                continue
            step_roles.add(srole)
            pmap = _role_param_map(roles_spec[srole])
            for field in ("inputs", "outputs"):
                mapping = step.get(field)
                if mapping is None:
                    continue
                if not isinstance(mapping, dict):
                    fail_fn(
                        "BUNDLE_PIPELINE_STEP_INVALID",
                        f"`pipeline_graph.steps.{phase}[{idx}].{field}` must be an object.",
                    )
                    continue
                for pkey in mapping:
                    if str(pkey) not in pmap:
                        fail_fn(
                            "BUNDLE_PIPELINE_STEP_INVALID",
                            f"`pipeline_graph.steps.{phase}[{idx}]` (`{srole}`) {field} key `{pkey}` "
                            f"is absent from `roles_spec.{srole}.c_abi_params`.",
                        )

    if eff_profile:
        for rname in sorted(roles_spec):
            if _is_orphan_exempt_role(rname):
                continue
            if rname not in step_roles:
                fail_fn(
                    "BUNDLE_PIPELINE_ORPHAN_ROLE",
                    f"Core role `{rname}` under profile `{eff_profile}` does not appear in any `pipeline_graph.steps` entry.",
                )
            if not _is_disconnected_exempt_role(rname, roles_spec, eff_profile) and rname not in edge_roles:
                fail_fn(
                    "BUNDLE_PIPELINE_DISCONNECTED_ROLE",
                    f"Core role `{rname}` under profile `{eff_profile}` appears in zero `pipeline_graph.edges`.",
                )


def _check_kv_and_hadamard_contracts(
    roles_spec: dict[str, dict[str, Any]],
    fail_fn: Any,
    warnings: list[str],
) -> None:
    """Enforce cross-role KV codec/layout parity and Hadamard producer requirements."""
    has_epilogue_role = any(str(rs.get("op") or "") == "norm_quant" for rs in roles_spec.values() if isinstance(rs, dict))
    has_hadamard_producer = any(bool(rs.get("hadamard_producer")) for rs in roles_spec.values() if isinstance(rs, dict))
    kv_producers: list[tuple[str, dict[str, Any]]] = []
    kv_consumers: list[tuple[str, dict[str, Any]]] = []
    kv_repack_modes: set[str] = set()
    for rname, rs in roles_spec.items():
        if not isinstance(rs, dict):
            continue
        hc = rs.get("hadamard_contract") or {}
        if str(hc.get("policy") or "") == "required" and not has_hadamard_producer:
            if has_epilogue_role:
                fail_fn(
                    "BUNDLE_HADAMARD_PRODUCER_MISSING",
                    f"Role `{rname}` (`{rs.get('mode')}`) requires Hadamard rotation (`{hc.get('kind')}`), "
                    "but bundle contains `norm_quant` roles without any FWHT producer.",
                )
            else:
                warnings.append(
                    f"EXTERNAL_HADAMARD_REQUIRED: role `{rname}` (`{rs.get('mode')}`) requires external `{hc.get('kind')}` input rotation."
                )
        kvc = rs.get("kv_contract")
        if isinstance(kvc, dict):
            kcid = str(kvc.get("codec_id") or "")
            if kcid not in KV_CODEC_REGISTRY:
                fail_fn("BUNDLE_UNKNOWN_KV_CODEC", f"Role `{rname}` declares unknown KV codec `{kcid}`.")
            rk = str(kvc.get("role_kind") or "")
            if rk == "producer":
                kv_producers.append((rname, kvc))
            elif rk == "consumer" and str(rs.get("mode") or "") not in ("retrieve_2stage", "dsa_indexer"):
                kv_consumers.append((rname, kvc))
            elif rk == "repack":
                kv_repack_modes.add(str(rs.get("mode") or ""))
    if kv_producers and kv_consumers:
        for pname, pk in kv_producers:
            for cname, ck in kv_consumers:
                if str(ck.get("codec_id")) == "bmma_1b":
                    continue
                same_codec = (
                    ck.get("codec_id") == pk.get("codec_id")
                    or ck.get("parent_storage") == pk.get("codec_id")
                )
                repack_bridges = (
                    str(ck.get("codec_id")) in ("k5v5", "k5v4", "k4v4", "k5v5_peel_hi4")
                    and "k5v5_split" in kv_repack_modes
                )
                if not same_codec and not repack_bridges:
                    fail_fn(
                        "BUNDLE_KV_CONTRACT_MISMATCH",
                        f"KV producer `{pname}` (`{pk.get('codec_id')}`) is incompatible with consumer `{cname}` "
                        f"(`{ck.get('codec_id')}`); add a matching KV producer or `repack/k5v5_split`.",
                    )
                if (
                    str(ck.get("kv_pack")) == "paged_4k"
                    and str(pk.get("kv_pack")) != "paged_4k"
                    and "tile_page4k" not in kv_repack_modes
                ):
                    fail_fn(
                        "BUNDLE_KV_CONTRACT_MISMATCH",
                        f"KV consumer `{cname}` expects `paged_4k`, but producer `{pname}` emits `{pk.get('kv_pack')}` without `repack/tile_page4k`.",
                    )
                if int(ck.get("head_dim") or 128) != int(pk.get("head_dim") or 128):
                    fail_fn(
                        "BUNDLE_KV_CONTRACT_MISMATCH",
                        f"KV head_dim mismatch: producer `{pname}` has D={pk.get('head_dim')} vs consumer `{cname}` D={ck.get('head_dim')}.",
                    )

    kv_cache_consumers: list[tuple[str, dict[str, Any]]] = []
    for rname, rs in roles_spec.items():
        if not isinstance(rs, dict):
            continue
        kvc = rs.get("kv_contract")
        if (
            isinstance(kvc, dict)
            and str(rs.get("op") or "") in ("attn_decode", "attn_verify")
            and str(kvc.get("codec_id") or "") != "bmma_1b"
            and str(rs.get("mode") or "") not in ("retrieve_2stage", "dsa_indexer")
        ):
            kv_cache_consumers.append((rname, kvc))
    if len(kv_cache_consumers) >= 2:
        c0_name, c0_kv = kv_cache_consumers[0]
        for ci_name, ci_kv in kv_cache_consumers[1:]:
            same_codec = (
                c0_kv.get("codec_id") == ci_kv.get("codec_id")
                or c0_kv.get("parent_storage") == ci_kv.get("codec_id")
                or ci_kv.get("parent_storage") == c0_kv.get("codec_id")
            )
            if not same_codec:
                fail_fn(
                    "BUNDLE_KV_CONTRACT_MISMATCH",
                    f"KV cache consumers `{c0_name}` (`{c0_kv.get('codec_id')}`) and `{ci_name}` "
                    f"(`{ci_kv.get('codec_id')}`) disagree on KV codec.",
                )
            if str(c0_kv.get("kv_pack") or "planar") != str(ci_kv.get("kv_pack") or "planar"):
                fail_fn(
                    "BUNDLE_KV_CONTRACT_MISMATCH",
                    f"KV cache consumers `{c0_name}` (`{c0_kv.get('kv_pack')}`) and `{ci_name}` "
                    f"(`{ci_kv.get('kv_pack')}`) disagree on `kv_pack` layout.",
                )
            if int(c0_kv.get("head_dim") or 128) != int(ci_kv.get("head_dim") or 128):
                fail_fn(
                    "BUNDLE_KV_CONTRACT_MISMATCH",
                    f"KV cache consumers `{c0_name}` (D={c0_kv.get('head_dim')}) and `{ci_name}` "
                    f"(D={ci_kv.get('head_dim')}) disagree on `head_dim`.",
                )


def _check_profile_requirements(
    bdir: Path,
    manifest: dict[str, Any],
    roles_spec: Any,
    emitted_rungs: list[str],
    profile: str,
    fail_fn: Any,
) -> None:
    """Validate optional `--profile` capability completeness across `roles_spec` and every emitted rung."""
    prof_norm = str(profile).strip().lower()
    reqs = BUNDLE_PROFILE_REQUIREMENTS.get(prof_norm)
    if reqs is None:
        fail_fn(
            "BUNDLE_UNKNOWN_PROFILE",
            f"Unknown `--profile` `{profile}` (supported: {', '.join(sorted(BUNDLE_PROFILE_REQUIREMENTS))}).",
        )
        return
    if not isinstance(roles_spec, dict):
        return
    m_traits = manifest.get("model_traits") or {}
    is_mla_dense = (
        prof_norm == "llm_dense"
        and str(m_traits.get("attn") or "").strip().lower() == "mla"
    )
    eff_reqs = [
        req for req in reqs
        if not (is_mla_dense and req.get("cap") == "kv_producer")
    ]
    role_pairs = [
        (str(rs.get("op") or ""), str(rs.get("mode") or ""))
        for rs in roles_spec.values()
        if isinstance(rs, dict)
    ]
    for req in eff_reqs:
        allowed_ops = set(req["ops"])
        allowed_modes = set(req["modes"])
        matched = any(
            (op_v in allowed_ops and (not allowed_modes or mode_v in allowed_modes))
            for op_v, mode_v in role_pairs
        )
        if not matched:
            fail_fn(
                "BUNDLE_PROFILE_MISSING_CAPABILITY",
                f"Profile `{prof_norm}` requires capability `{req['cap']}` "
                f"(op in {sorted(allowed_ops)}"
                + (f", mode in {sorted(allowed_modes)}" if allowed_modes else "")
                + "), which is absent from `roles_spec`.",
            )
    rungs_for_prof = manifest.get("rungs") or {}
    for r_id in emitted_rungs:
        rm_p = rungs_for_prof.get(r_id)
        rt_p = rm_p.get("role_tables") if isinstance(rm_p, dict) else None
        if not isinstance(rt_p, dict):
            continue
        rung_pairs: list[tuple[str, str]] = []
        for rn, rtab in rt_p.items():
            if not isinstance(rtab, dict) or not (rtab.get("variants") or []):
                continue
            rs = roles_spec.get(rn)
            if isinstance(rs, dict):
                rung_pairs.append((str(rs.get("op") or ""), str(rs.get("mode") or "")))
        for req in eff_reqs:
            allowed_ops = set(req["ops"])
            allowed_modes = set(req["modes"])
            if not any(
                (op_v in allowed_ops and (not allowed_modes or mode_v in allowed_modes))
                for op_v, mode_v in rung_pairs
            ):
                fail_fn(
                    "BUNDLE_PROFILE_MISSING_CAPABILITY",
                    f"Profile `{prof_norm}` rung `{r_id}` requires capability `{req['cap']}` "
                    f"(op in {sorted(allowed_ops)}"
                    + (f", mode in {sorted(allowed_modes)}" if allowed_modes else "")
                    + "), which is absent from `rungs.{r_id}.role_tables`.",
                )
    if prof_norm == "autonomous_ring":
        ring_p = bdir / "common" / "cg_ring_abi.h"
        if ring_p.is_file():
            rtxt = ring_p.read_text(encoding="utf-8", errors="replace")
            for sym_req in ("CgTelemetryEvent", "vram_mailbox_dev_ptr", "telemetry_mask", "CgWorkspaceReq", "CgKvPageXferSlot", "CG_CMD_INDEXED_PREFILL"):
                if sym_req not in rtxt:
                    fail_fn("BUNDLE_RING_ABI_INCOMPLETE", f"`common/cg_ring_abi.h` missing required symbol `{sym_req}`.")
        for rname, rs in roles_spec.items():
            if isinstance(rs, dict) and rs.get("graph_capture_safe") is False:
                fail_fn(
                    "BUNDLE_NOT_GRAPH_CAPTURE_SAFE",
                    f"Role `{rname}` (`{rs.get('op')}/{rs.get('mode')}`) has `graph_capture_safe=false` under `--profile autonomous_ring`.",
                )

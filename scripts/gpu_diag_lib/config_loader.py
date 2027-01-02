"""Stdlib `tomllib` SSoT loader and fail-closed schema validator for `config/*.toml`."""
from __future__ import annotations

import functools
import re
import tomllib
from pathlib import Path
from typing import Any

SKILL_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = SKILL_ROOT / "config"

REQUIRED_CONFIG_FILES: tuple[str, ...] = (
    "backends.toml",
    "file_routing.toml",
    "bundle_roles.toml",
    "pipeline_graph.toml",
    "domains_and_naming.toml",
    "cuda/rungs.toml",
    "codecs.toml",
    "profiles_and_perf.toml",
    "cuda/hw_pipe_model.toml",
    "cuda/candidates.toml",
    "cuda/quant_catalog.toml",
    "cuda/kernel_wiring.toml",
    "abi_schema.toml",
    "xe/rungs.toml",
    "xe/isa_gates.toml",
    "xe/audit_checks.toml",
    "xe/profiler_rules.toml",
    "xe/faial_opencl.toml",
    "xe/sync_rules.toml",
    "xe/sanitize_backends.toml",
    "xe/gtpin_rules.toml",
    "xe/hygiene_rules.toml",
    "intel_cpu/rungs.toml",
    "intel_cpu/isa_gates.toml",
    "kb_signal_pairs.toml",
    "docker_images.toml",
    "triage_xe_rules.toml",
)


@functools.cache
def load_config(filename: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load and parse a TOML SSoT config file via stdlib `tomllib` (cached per path)."""
    base = config_dir if config_dir is not None else CONFIG_DIR
    path = base / filename
    if not path.is_file() and "/" not in filename and (base / "cuda" / filename).is_file():
        path = base / "cuda" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing SSoT config file: {path}")
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config `{path}` must decode to a TOML table.")
    return data


def load_backends_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("backends.toml", config_dir)


def load_file_routing_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("file_routing.toml", config_dir)


def load_bundle_roles_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("bundle_roles.toml", config_dir)


def load_pipeline_graph_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("pipeline_graph.toml", config_dir)


def load_domains_and_naming_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("domains_and_naming.toml", config_dir)


def load_rungs_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("cuda/rungs.toml", config_dir)


def load_codecs_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("codecs.toml", config_dir)


def load_profiles_and_perf_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("profiles_and_perf.toml", config_dir)


def load_hw_pipe_model_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("cuda/hw_pipe_model.toml", config_dir)


def load_candidates_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("cuda/candidates.toml", config_dir)


def load_quant_catalog_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("cuda/quant_catalog.toml", config_dir)


def load_kernel_wiring_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("cuda/kernel_wiring.toml", config_dir)


def load_abi_schema_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("abi_schema.toml", config_dir)


def load_xe_rungs_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("xe/rungs.toml", config_dir)


def load_xe_isa_gates_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("xe/isa_gates.toml", config_dir)


def load_xe_audit_checks_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("xe/audit_checks.toml", config_dir)


def load_xe_profiler_rules_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("xe/profiler_rules.toml", config_dir)


def load_xe_faial_opencl_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("xe/faial_opencl.toml", config_dir)


def load_xe_sync_rules_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("xe/sync_rules.toml", config_dir)


def load_xe_sanitize_backends_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("xe/sanitize_backends.toml", config_dir)


def load_xe_gtpin_rules_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("xe/gtpin_rules.toml", config_dir)


def load_xe_hygiene_rules_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("xe/hygiene_rules.toml", config_dir)


def load_intel_cpu_rungs_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("intel_cpu/rungs.toml", config_dir)


def load_intel_cpu_isa_gates_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("intel_cpu/isa_gates.toml", config_dir)


def load_kb_signal_pairs_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("kb_signal_pairs.toml", config_dir)


def load_docker_images_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("docker_images.toml", config_dir)


def load_triage_xe_rules_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    return load_config("triage_xe_rules.toml", config_dir)


_C_FIELD_ALIGN: dict[str, tuple[int, int]] = {
    "uint8_t": (1, 1),
    "int8_t": (1, 1),
    "uint16_t": (2, 2),
    "int16_t": (2, 2),
    "uint32_t": (4, 4),
    "int32_t": (4, 4),
    "float": (4, 4),
    "uint64_t": (8, 8),
    "int64_t": (8, 8),
    "double": (8, 8),
}

_MULTI_RATE_CATALOG_FAMILIES: dict[str, tuple[str, ...]] = {
    "exl3_half_mcg": (
        "exl3_half_mcg_1p5b",
        "exl3_half_mcg_2p5b",
        "exl3_half_mcg_3p5b",
        "exl3_half_mcg_4p5b",
    ),
    "exl3_half_mul1": (
        "exl3_half_mul1_1p5b",
        "exl3_half_mul1_2p5b",
        "exl3_half_mul1_3p5b",
        "exl3_half_mul1_4p5b",
    ),
}


def _collect_expected_weight_codecs(cd: dict[str, Any], qc: dict[str, Any]) -> set[str]:
    wmap = {str(k): str(v) for k, v in (cd.get("weight_mode_to_codec") or {}).items()}
    raw: set[str] = set()
    quants_tbl = qc.get("quants") or {}
    for grp in (
        "planar_imma",
        "vdict",
        "modern_gemv",
        "modern_imma",
        "gguf",
        "gemv_base",
        "imma_base",
        "imma_swapab_only",
        "imma_s4",
    ):
        raw.update(str(x) for x in quants_tbl.get(grp) or ())
    for tbl in (
        "ext_gemv_specs",
        "exl3_bits",
        "fitq2_specs",
        "gguf_block_elems",
        "scale_word_k_extra",
        "swapab_spec_static",
        "imma_s4_specs",
    ):
        raw.update(str(k) for k in (qc.get(tbl) or {}))
    expanded: set[str] = set()
    for item in raw:
        canon = wmap.get(item.strip().lower(), item.strip().lower())
        if canon in _MULTI_RATE_CATALOG_FAMILIES:
            expanded.update(_MULTI_RATE_CATALOG_FAMILIES[canon])
        else:
            expanded.add(canon)
    expanded.update({"ozaki2_soa", "bf16_tca_tbe", "fp8_e4m3_tca_tbe", "fp32", "fp16", "bf16", "int8_row"})
    return expanded


def _validate_abi_and_weight_codecs(
    ab: dict[str, Any],
    cd: dict[str, Any],
    qc: dict[str, Any],
    errs: list[str],
) -> None:
    if int(ab.get("abi_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `abi_schema.toml` `abi_version` must be 1 (got {ab.get('abi_version')!r}).")
    consts = ab.get("constants") or {}
    for sec in (
        "dtype",
        "basis",
        "layout",
        "scale_fmt",
        "edge",
        "edge_flag",
        "requant_flag",
        "holdout_flag",
        "hessian_flag",
        "plan_flag",
        "err",
    ):
        if not isinstance(consts.get(sec), dict) or not consts.get(sec):
            errs.append(f"CONFIG_SSOT_INVALID: `abi_schema.toml` missing or empty `[constants.{sec}]`.")

    s_order = list(ab.get("struct_order") or [])
    structs = ab.get("structs") or {}
    if not s_order or set(s_order) != set(structs.keys()):
        errs.append("CONFIG_SSOT_INVALID: `abi_schema.toml` `struct_order` does not match `[structs.*]`.")
    for sname in s_order:
        spec = structs.get(sname) or {}
        if spec.get("header") not in ("codec", "requant"):
            errs.append(f"CONFIG_SSOT_INVALID: `abi_schema.toml` struct `{sname}` invalid header `{spec.get('header')}`.")
        fields = list(spec.get("fields") or [])
        if (
            len(fields) < 2
            or fields[0].get("name") != "struct_size"
            or fields[0].get("type") != "uint32_t"
            or fields[1].get("name") != "abi_version"
            or fields[1].get("type") != "uint32_t"
        ):
            errs.append(f"CONFIG_SSOT_INVALID: `abi_schema.toml` struct `{sname}` must begin with uint32_t struct_size, abi_version.")
            continue
        off = 0
        max_align = 1
        for fld in fields:
            ft = str(fld.get("type") or "")
            if ft not in _C_FIELD_ALIGN:
                errs.append(f"CONFIG_SSOT_INVALID: `abi_schema.toml` struct `{sname}.{fld.get('name')}` forbidden type `{ft}`.")
                break
            fsz, fal = _C_FIELD_ALIGN[ft]
            if off % fal != 0:
                errs.append(f"CONFIG_SSOT_INVALID: `abi_schema.toml` struct `{sname}.{fld.get('name')}` has hidden padding at offset {off}.")
            off += fsz
            max_align = max(max_align, fal)
        if off % max_align != 0:
            errs.append(f"CONFIG_SSOT_INVALID: `abi_schema.toml` struct `{sname}` has trailing padding ({off} % {max_align} != 0).")
        if off != int(spec.get("size_bytes") or -1):
            errs.append(f"CONFIG_SSOT_INVALID: `abi_schema.toml` struct `{sname}` size_bytes={spec.get('size_bytes')} != computed {off}.")

    # Validate KV ear_floor + cvar10_tv_max
    for kv_id, kv_sp in (cd.get("kv_codecs") or {}).items():
        inv = kv_sp.get("accuracy_invariants") or {}
        for k_nm in ("ear_floor", "cvar10_tv_max"):
            if k_nm not in inv or not isinstance(inv[k_nm], (int, float)) or not (0.0 <= float(inv[k_nm]) <= 1.0):
                errs.append(f"CONFIG_SSOT_INVALID: `codecs.toml` `kv_codecs.{kv_id}.accuracy_invariants.{k_nm}` must be float in [0, 1].")

    # Validate weight_codecs
    wc = cd.get("weight_codecs") or {}
    if not isinstance(wc, dict) or not wc:
        errs.append("CONFIG_SSOT_INVALID: `codecs.toml` missing or empty `[weight_codecs]`.")
        return
    valid_bases = set((consts.get("basis") or {}).keys())
    valid_layouts = set((consts.get("layout") or {}).keys())
    valid_tiers = {"T0", "T1", "T2", "T3", "T4", "T5", "T6"}
    seen_cids: dict[int, str] = {}
    for wname, wsp in wc.items():
        cid = wsp.get("codec_id")
        if not isinstance(cid, int) or isinstance(cid, bool) or not (1 <= cid <= 255):
            errs.append(f"CONFIG_SSOT_INVALID: `weight_codecs.{wname}` codec_id must be int in 1..255 (got {cid!r}).")
        elif cid in seen_cids:
            errs.append(f"CONFIG_SSOT_INVALID: duplicate codec_id {cid} in `weight_codecs.{wname}` and `weight_codecs.{seen_cids[cid]}`.")
        else:
            seen_cids[cid] = wname
        for pos_k in ("bpw_x1000", "block_elems", "block_bytes", "slab_row_align", "k_align", "align_bytes", "supported_layouts_mask"):
            val = wsp.get(pos_k)
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                errs.append(f"CONFIG_SSOT_INVALID: `weight_codecs.{wname}.{pos_k}` must be positive int (got {val!r}).")
        if str(wsp.get("required_basis") or "") not in valid_bases:
            errs.append(f"CONFIG_SSOT_INVALID: `weight_codecs.{wname}.required_basis` invalid `{wsp.get('required_basis')}`.")
        if str(wsp.get("default_layout") or "") not in valid_layouts:
            errs.append(f"CONFIG_SSOT_INVALID: `weight_codecs.{wname}.default_layout` invalid `{wsp.get('default_layout')}`.")
        if str(wsp.get("tier") or "") not in valid_tiers:
            errs.append(f"CONFIG_SSOT_INVALID: `weight_codecs.{wname}.tier` invalid `{wsp.get('tier')}`.")
        if not isinstance(wsp.get("is_asymmetric"), bool):
            errs.append(f"CONFIG_SSOT_INVALID: `weight_codecs.{wname}.is_asymmetric` must be bool.")
        if not isinstance(wsp.get("min_sm"), int) or wsp.get("min_sm", 0) < 61:
            errs.append(f"CONFIG_SSOT_INVALID: `weight_codecs.{wname}.min_sm` must be >= 61.")

    expected_wc = _collect_expected_weight_codecs(cd, qc)
    missing_wc = sorted(expected_wc - set(wc.keys()))
    if missing_wc:
        errs.append(f"CONFIG_SSOT_INVALID: `codecs.toml` `[weight_codecs]` missing catalog codecs: {', '.join(missing_wc)}.")

    # Validate [requant_rules]
    rr = cd.get("requant_rules") or {}
    if not isinstance(rr, dict) or not rr:
        errs.append("CONFIG_SSOT_INVALID: `codecs.toml` missing or empty `[requant_rules]`.")
        return
    req_classes = set((consts.get("edge") or {}).keys())
    if {str(x) for x in rr.get("classes") or ()} != req_classes:
        errs.append("CONFIG_SSOT_INVALID: `codecs.toml` `[requant_rules].classes` mismatches `abi_schema.toml` `[constants.edge]`.")
    for pair_key in ("entropy_lossless_pairs", "lossless_repack_edges", "zero_repack_peel_edges", "near_lossless_repack_edges"):
        for pair in rr.get(pair_key) or ():
            if not isinstance(pair, list) or len(pair) != 2 or pair[0] not in wc or pair[1] not in wc:
                errs.append(f"CONFIG_SSOT_INVALID: `requant_rules.{pair_key}` contains invalid codec pair {pair!r}.")
    for cname in rr.get("two_pass_codecs") or ():
        if cname not in wc:
            errs.append(f"CONFIG_SSOT_INVALID: `requant_rules.two_pass_codecs` references unknown codec `{cname}`.")


def _validate_bundle_roles(
    br: dict[str, Any],
    cd: dict[str, Any],
    pp: dict[str, Any],
    dn: dict[str, Any],
    errs: list[str],
) -> None:
    if int(br.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `bundle_roles.toml` `schema_version` must be 1 (got {br.get('schema_version')!r}).")
    wc = cd.get("weight_codecs") or {}
    op_domains = dn.get("op_domains") or {}
    prof_set = set(pp.get("profile_order") or ())
    bmf = br.get("bmf") or {}
    for cname in bmf.get("codecs") or ():
        if str(cname) not in wc:
            errs.append(f"CONFIG_SSOT_INVALID: `bundle_roles.toml` `bmf.codecs` references unknown codec `{cname}`.")
    for prof_k in (br.get("profile_trait_overrides") or {}):
        if str(prof_k) not in prof_set:
            errs.append(f"CONFIG_SSOT_INVALID: `bundle_roles.toml` `profile_trait_overrides.{prof_k}` references unknown profile.")
    for grp_name, entries in (br.get("static_role_groups") or {}).items():
        for ent in entries or ():
            op_k = str((ent or {}).get("op") or "")
            if op_k not in op_domains:
                errs.append(
                    f"CONFIG_SSOT_INVALID: `bundle_roles.toml` `static_role_groups.{grp_name}` role `{ent.get('role')}` references unknown op `{op_k}`."
                )
    for ent in br.get("autonomous_ring_roles") or ():
        op_k = str((ent or {}).get("op") or "")
        if op_k not in op_domains:
            errs.append(f"CONFIG_SSOT_INVALID: `bundle_roles.toml` `autonomous_ring_roles` references unknown op `{op_k}`.")
    pa = br.get("pipeline_api") or {}
    for req_pa in ("scalar_c11_map", "linear_contract", "linear_bind_map", "role_has_flags", "aux_non_dispatch_proj_roles"):
        if not pa.get(req_pa):
            errs.append(f"CONFIG_SSOT_INVALID: `bundle_roles.toml` missing or empty `[pipeline_api.{req_pa}]`.")


def _validate_pipeline_graph(pg: dict[str, Any], errs: list[str]) -> None:
    if int(pg.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `pipeline_graph.toml` `schema_version` must be 1 (got {pg.get('schema_version')!r}).")
    for req_sec in ("ptr_compatibility", "graph_checks", "role_selectors", "base_tensors", "role_ports", "core_phases", "core_edges"):
        if not isinstance(pg.get(req_sec), dict) or not pg.get(req_sec):
            errs.append(f"CONFIG_SSOT_INVALID: `pipeline_graph.toml` missing or empty `[{req_sec}]`.")
    ports = pg.get("role_ports") or {}
    for ph_name in ("prefill", "decode", "verify"):
        ph = (pg.get("core_phases") or {}).get(ph_name) or {}
        for item in ph.get("items") or ():
            if not isinstance(item, list) or len(item) < 2 or str(item[1]) not in ports:
                errs.append(f"CONFIG_SSOT_INVALID: `pipeline_graph.toml` core phase `{ph_name}` references unknown port `{item!r}`.")
    for dp in pg.get("domain_phases") or ():
        dnm = str((dp or {}).get("name") or "")
        for item in (dp or {}).get("items") or ():
            if not isinstance(item, list) or len(item) < 2 or str(item[1]) not in ports:
                errs.append(f"CONFIG_SSOT_INVALID: `pipeline_graph.toml` domain phase `{dnm}` references unknown port `{item!r}`.")
        ifs = (dp or {}).get("items_from_selector")
        if ifs and (len(ifs) != 2 or str(ifs[0]) not in (pg.get("role_selectors") or {}) or str(ifs[1]) not in ports):
            errs.append(f"CONFIG_SSOT_INVALID: `pipeline_graph.toml` domain phase `{dnm}` has invalid `items_from_selector={ifs!r}`.")


def _validate_xe_configs(xr: dict[str, Any], xg: dict[str, Any], errs: list[str]) -> None:
    if int(xr.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` `schema_version` must be 1 (got {xr.get('schema_version')!r}).")
    rungs = xr.get("rungs") or {}
    if not isinstance(rungs, dict) or not rungs:
        errs.append("CONFIG_SSOT_INVALID: `xe/rungs.toml` missing or empty `[rungs]`.")
        return
    fb = str(xr.get("fallback_arch") or "")
    if fb not in rungs:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` `fallback_arch` `{fb}` not in `[rungs]`.")
    for alias, target in (xr.get("aliases") or {}).items():
        if str(target) not in rungs:
            errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` alias `{alias}` -> unknown rung `{target}`.")
    profiles = xr.get("profiles") or {}
    def_prof = str(xr.get("default_profile") or "")
    if def_prof not in profiles:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` `default_profile` `{def_prof}` not in `[profiles]`.")
    for pname, plist in profiles.items():
        if not isinstance(plist, list) or not plist:
            errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` profile `{pname}` must be a non-empty list.")
            continue
        for a in plist:
            if str(a) not in rungs:
                errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` profile `{pname}` references unknown rung `{a}`.")
    for rname, spec in rungs.items():
        if int(spec.get("grf_bytes") or 0) not in (32, 64):
            errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` `rungs.{rname}.grf_bytes` must be 32 or 64.")
        if int(spec.get("xmx_lanes", -1)) not in (0, 8, 16):
            errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` `rungs.{rname}.xmx_lanes` must be 0, 8, or 16.")
        tiers = spec.get("grf_tiers") or []
        if not isinstance(tiers, list) or not tiers or sorted(tiers) != list(tiers) or any(int(t) <= 0 for t in tiers):
            errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` `rungs.{rname}.grf_tiers` must be sorted positive ints.")
    for dev_id, dspec in (xr.get("pci_devices") or {}).items():
        d_arch = str((dspec or {}).get("arch") or "")
        if d_arch and d_arch not in rungs:
            errs.append(f"CONFIG_SSOT_INVALID: `xe/rungs.toml` `pci_devices.{dev_id}.arch` references unknown rung `{d_arch}`.")

    if int(xg.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/isa_gates.toml` `schema_version` must be 1 (got {xg.get('schema_version')!r}).")
    rules = xg.get("rules") or {}
    if not isinstance(rules, dict) or not rules:
        errs.append("CONFIG_SSOT_INVALID: `xe/isa_gates.toml` missing or empty `[rules]`.")
    valid_kinds = {"forbid_field_gt0", "require_field_gt0", "require_min", "require_max", "simd8_xmx", "forbid_dp4a_only"}
    for rname, rspec in rules.items():
        if str(rspec.get("kind") or "") not in valid_kinds:
            errs.append(f"CONFIG_SSOT_INVALID: `xe/isa_gates.toml` `rules.{rname}.kind` invalid `{rspec.get('kind')}`.")
        if not str(rspec.get("field") or "") or not str(rspec.get("desc") or ""):
            errs.append(f"CONFIG_SSOT_INVALID: `xe/isa_gates.toml` `rules.{rname}` missing `field` or `desc`.")


def _validate_extra_skill_configs(
    skill_dir: Path,
    loaded: dict[str, dict[str, Any]],
    errs: list[str],
) -> None:
    # 1) kb_signal_pairs.toml
    kb_sp = loaded["kb_signal_pairs.toml"]
    if int(kb_sp.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `kb_signal_pairs.toml` `schema_version` must be 1 (got {kb_sp.get('schema_version')!r}).")
    bn_groups = (kb_sp.get("bottleneck_aliases") or {}).get("groups") or []
    if not isinstance(bn_groups, list) or not bn_groups:
        errs.append("CONFIG_SSOT_INVALID: `kb_signal_pairs.toml` missing or empty `[bottleneck_aliases].groups`.")
    sigs = kb_sp.get("signals") or {}
    if not isinstance(sigs, dict) or not sigs:
        errs.append("CONFIG_SSOT_INVALID: `kb_signal_pairs.toml` missing or empty `[signals]`.")
    else:
        for sname, sp in sigs.items():
            if not isinstance(sp, dict) or (not str(sp.get("anti") or "").strip() and not str(sp.get("win") or "").strip()):
                errs.append(f"CONFIG_SSOT_INVALID: `kb_signal_pairs.toml` signal `{sname}` must specify non-empty `anti` or `win`.")

    # 2) docker_images.toml
    dk = loaded["docker_images.toml"]
    if int(dk.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `docker_images.toml` `schema_version` must be 1 (got {dk.get('schema_version')!r}).")
    dk_def = dk.get("defaults") or {}
    if not str(dk_def.get("managed_label_key") or "").strip():
        errs.append("CONFIG_SSOT_INVALID: `docker_images.toml` missing `[defaults].managed_label_key`.")
    if not list(dk_def.get("valid_reuse_modes") or ()):
        errs.append("CONFIG_SSOT_INVALID: `docker_images.toml` missing `[defaults].valid_reuse_modes`.")
    dk_imgs = dk.get("images") or {}
    if not isinstance(dk_imgs, dict) or not dk_imgs:
        errs.append("CONFIG_SSOT_INVALID: `docker_images.toml` missing or empty `[images]`.")
    else:
        docker_dir = skill_dir / "docker"
        for tname, ispec in dk_imgs.items():
            df = str((ispec or {}).get("dockerfile") or "").strip()
            dtag = str((ispec or {}).get("default_tag") or "").strip()
            if not dtag:
                errs.append(f"CONFIG_SSOT_INVALID: `docker_images.toml` `images.{tname}` missing `default_tag`.")
            if not df:
                errs.append(f"CONFIG_SSOT_INVALID: `docker_images.toml` `images.{tname}` missing `dockerfile`.")
            elif docker_dir.is_dir() and not (docker_dir / df).is_file():
                errs.append(f"CONFIG_SSOT_INVALID: `docker_images.toml` `images.{tname}` references missing `docker/{df}`.")

    # 3) triage_xe_rules.toml
    tx = loaded["triage_xe_rules.toml"]
    if int(tx.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `triage_xe_rules.toml` `schema_version` must be 1 (got {tx.get('schema_version')!r}).")
    valid_sevs = {"HIGH", "MEDIUM", "INFO"}
    isa_f = tx.get("xe_isa_findings") or []
    if not isinstance(isa_f, list) or not isa_f:
        errs.append("CONFIG_SSOT_INVALID: `triage_xe_rules.toml` missing or empty `[[xe_isa_findings]]`.")
    for idx, row in enumerate(isa_f):
        sev = str((row or {}).get("severity") or "")
        evk = str((row or {}).get("evidence_key") or "")
        if sev not in valid_sevs:
            errs.append(f"CONFIG_SSOT_INVALID: `triage_xe_rules.toml` `xe_isa_findings[{idx}].severity` invalid `{sev}`.")
        if evk not in ("kernels", "hits"):
            errs.append(f"CONFIG_SSOT_INVALID: `triage_xe_rules.toml` `xe_isa_findings[{idx}].evidence_key` invalid `{evk}`.")
        if not str((row or {}).get("audit_key") or "") or not str((row or {}).get("category") or "") or not str((row or {}).get("title_template") or ""):
            errs.append(f"CONFIG_SSOT_INVALID: `triage_xe_rules.toml` `xe_isa_findings[{idx}]` missing required field.")
    trap_f = tx.get("xe_source_trap_findings") or []
    if not isinstance(trap_f, list) or not trap_f:
        errs.append("CONFIG_SSOT_INVALID: `triage_xe_rules.toml` missing or empty `[[xe_source_trap_findings]]`.")
    seen_codes: set[str] = set()
    for idx, row in enumerate(trap_f):
        code = str((row or {}).get("code") or "")
        sev = str((row or {}).get("severity") or "")
        if not code:
            errs.append(f"CONFIG_SSOT_INVALID: `triage_xe_rules.toml` `xe_source_trap_findings[{idx}]` missing `code`.")
        elif code in seen_codes:
            errs.append(f"CONFIG_SSOT_INVALID: `triage_xe_rules.toml` duplicate trap code `{code}`.")
        else:
            seen_codes.add(code)
        if sev not in valid_sevs:
            errs.append(f"CONFIG_SSOT_INVALID: `triage_xe_rules.toml` `xe_source_trap_findings[{idx}].severity` invalid `{sev}`.")

    # 4) xe/audit_checks.toml
    xa = loaded["xe/audit_checks.toml"]
    if int(xa.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/audit_checks.toml` `schema_version` must be 1 (got {xa.get('schema_version')!r}).")
    san = xa.get("sanitize") or {}
    if san.get("error_regex"):
        try:
            re.compile(str(san["error_regex"]))
        except re.error as exc:
            errs.append(f"CONFIG_SSOT_INVALID: `xe/audit_checks.toml` `sanitize.error_regex` invalid regex: {exc}")
    seen_isa_ids: set[str] = set()
    for idx, row in enumerate(xa.get("isa_checks") or ()):
        cid = str((row or {}).get("id") or "")
        if not cid or not str((row or {}).get("result_key") or ""):
            errs.append(f"CONFIG_SSOT_INVALID: `xe/audit_checks.toml` `isa_checks[{idx}]` missing `id` or `result_key`.")
        elif cid in seen_isa_ids:
            errs.append(f"CONFIG_SSOT_INVALID: `xe/audit_checks.toml` duplicate `isa_checks.id` `{cid}`.")
        else:
            seen_isa_ids.add(cid)
    for idx, row in enumerate(xa.get("source_traps") or ()):
        tcode = str((row or {}).get("code") or f"idx_{idx}")
        for rk in ("line_regex", "line_require_regex", "file_require_regex", "file_require_regex_2", "file_forbid_regex", "context_forbid_regex"):
            if (row or {}).get(rk):
                try:
                    re.compile(str(row[rk]))
                except re.error as exc:
                    errs.append(f"CONFIG_SSOT_INVALID: `xe/audit_checks.toml` `source_traps.{tcode}.{rk}` invalid regex: {exc}")

    # 5) xe/profiler_rules.toml
    xp = loaded["xe/profiler_rules.toml"]
    if int(xp.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/profiler_rules.toml` `schema_version` must be 1 (got {xp.get('schema_version')!r}).")
    for req_sec in ("sysfs", "trace_thresholds", "hotspot_diagnoses"):
        if not isinstance(xp.get(req_sec), dict) or not xp.get(req_sec):
            errs.append(f"CONFIG_SSOT_INVALID: `xe/profiler_rules.toml` missing or empty `[{req_sec}]`.")

    # 6) file_routing.toml
    fr = loaded["file_routing.toml"]
    if int(fr.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `file_routing.toml` `schema_version` must be 1 (got {fr.get('schema_version')!r}).")
    valid_plats = {str(p) for p in ((fr.get("platforms") or {}).get("valid") or ())}
    if not valid_plats:
        errs.append("CONFIG_SSOT_INVALID: `file_routing.toml` missing or empty `[platforms].valid`.")
    exts = fr.get("extensions") or {}
    if not isinstance(exts, dict) or not exts:
        errs.append("CONFIG_SSOT_INVALID: `file_routing.toml` missing or empty `[extensions]`.")
    else:
        for ext_k, spec in exts.items():
            if not str(ext_k).startswith(".") or not isinstance(spec, dict):
                errs.append(f"CONFIG_SSOT_INVALID: `file_routing.toml` invalid extension key `{ext_k}`.")
                continue
            dp = str(spec.get("default_platform") or "")
            sp = [str(x) for x in (spec.get("supported_platforms") or ())]
            dv = [str(x) for x in (spec.get("default_verifiers") or ())]
            if not str(spec.get("language") or ""):
                errs.append(f"CONFIG_SSOT_INVALID: `file_routing.toml` `extensions.{ext_k}` missing `language`.")
            if dp not in valid_plats or dp not in sp:
                errs.append(f"CONFIG_SSOT_INVALID: `file_routing.toml` `extensions.{ext_k}` invalid `default_platform` `{dp}`.")
            for p_item in sp:
                if p_item not in valid_plats:
                    errs.append(f"CONFIG_SSOT_INVALID: `file_routing.toml` `extensions.{ext_k}` unknown platform `{p_item}`.")
            if not dv:
                errs.append(f"CONFIG_SSOT_INVALID: `file_routing.toml` `extensions.{ext_k}` empty `default_verifiers`.")
    tools_tbl = fr.get("tools") or {}
    if not isinstance(tools_tbl, dict) or not tools_tbl:
        errs.append("CONFIG_SSOT_INVALID: `file_routing.toml` missing or empty `[tools]`.")
    else:
        for t_id, t_spec in tools_tbl.items():
            if not isinstance(t_spec, dict) or not (t_spec.get("host_bins") or ()):
                errs.append(f"CONFIG_SSOT_INVALID: `file_routing.toml` `tools.{t_id}` missing non-empty `host_bins`.")
            dt = str((t_spec or {}).get("docker_target") or "").strip()
            if not dt:
                errs.append(f"CONFIG_SSOT_INVALID: `file_routing.toml` `tools.{t_id}` missing `docker_target`.")
            elif isinstance(dk_imgs, dict) and dt not in dk_imgs:
                errs.append(
                    f"CONFIG_SSOT_INVALID: `file_routing.toml` `tools.{t_id}.docker_target` `{dt}` not found in `docker_images.toml`."
                )

    # 7) xe/faial_opencl.toml
    xf = loaded["xe/faial_opencl.toml"]
    if int(xf.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/faial_opencl.toml` `schema_version` must be 1 (got {xf.get('schema_version')!r}).")
    xf_def = xf.get("defaults") or {}
    shim_rel = str(xf_def.get("shim_relpath") or "").strip()
    if not shim_rel:
        errs.append("CONFIG_SSOT_INVALID: `xe/faial_opencl.toml` missing `[defaults].shim_relpath`.")
    elif (skill_dir / "docker").is_dir() and not (skill_dir / shim_rel).is_file():
        errs.append(f"CONFIG_SSOT_INVALID: `xe/faial_opencl.toml` missing shim file `{shim_rel}`.")
    xf_profs = xf.get("arch_profiles") or {}
    if not isinstance(xf_profs, dict) or not xf_profs:
        errs.append("CONFIG_SSOT_INVALID: `xe/faial_opencl.toml` missing or empty `[arch_profiles]`.")
    else:
        for pid, pspec in xf_profs.items():
            if not isinstance(pspec, dict) or not (pspec.get("archs") or ()):
                errs.append(f"CONFIG_SSOT_INVALID: `xe/faial_opencl.toml` `arch_profiles.{pid}` missing `archs`.")
                continue
            if int(pspec.get("warp_size") or 0) <= 0:
                errs.append(f"CONFIG_SSOT_INVALID: `xe/faial_opencl.toml` `arch_profiles.{pid}` invalid `warp_size`.")
            if int(pspec.get("bank_count", -1)) < 0:
                errs.append(f"CONFIG_SSOT_INVALID: `xe/faial_opencl.toml` `arch_profiles.{pid}` invalid `bank_count`.")
    for idx, prule in enumerate(xf.get("preprocess_rules") or ()):
        try:
            re.compile(str((prule or {}).get("pattern") or ""))
        except re.error as exc:
            errs.append(f"CONFIG_SSOT_INVALID: `xe/faial_opencl.toml` `preprocess_rules[{idx}]` invalid regex: {exc}")

    # 8) xe/sync_rules.toml
    xs = loaded["xe/sync_rules.toml"]
    if int(xs.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/sync_rules.toml` `schema_version` must be 1 (got {xs.get('schema_version')!r}).")
    xs_comp = xs.get("compiler") or {}
    stub_rel = str(xs_comp.get("stub_header_relpath") or "").strip()
    if not stub_rel:
        errs.append("CONFIG_SSOT_INVALID: `xe/sync_rules.toml` missing `[compiler].stub_header_relpath`.")
    elif (skill_dir / "docker").is_dir() and not (skill_dir / stub_rel).is_file():
        errs.append(f"CONFIG_SSOT_INVALID: `xe/sync_rules.toml` missing stub header `{stub_rel}`.")
    xs_ir = xs.get("ir_patterns") or {}
    for rk in ("kernel_calling_convs", "thread_id_divergent_calls", "wg_barrier_calls", "split_barrier_arrive_calls", "split_barrier_wait_calls", "subgroup_collective_calls"):
        if not list(xs_ir.get(rk) or ()):
            errs.append(f"CONFIG_SSOT_INVALID: `xe/sync_rules.toml` `[ir_patterns].{rk}` must be non-empty.")

    # 9) intel_cpu/rungs.toml
    icr = loaded["intel_cpu/rungs.toml"]
    if int(icr.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `intel_cpu/rungs.toml` `schema_version` must be 1 (got {icr.get('schema_version')!r}).")
    ic_rungs = icr.get("rungs") or {}
    ic_profs = icr.get("profiles") or {}
    if not isinstance(ic_rungs, dict) or not ic_rungs:
        errs.append("CONFIG_SSOT_INVALID: `intel_cpu/rungs.toml` missing or empty `[rungs]`.")
    for p_name, p_list in (ic_profs.items() if isinstance(ic_profs, dict) else ()):
        for a_name in p_list or ():
            if str(a_name) not in ic_rungs:
                errs.append(f"CONFIG_SSOT_INVALID: `intel_cpu/rungs.toml` profile `{p_name}` references unknown rung `{a_name}`.")
    for r_name, r_spec in (ic_rungs.items() if isinstance(ic_rungs, dict) else ()):
        if not str((r_spec or {}).get("opencl_aot_march") or "").strip() or not str((r_spec or {}).get("llvm_mca_mcpu") or "").strip():
            errs.append(f"CONFIG_SSOT_INVALID: `intel_cpu/rungs.toml` rung `{r_name}` missing `opencl_aot_march` or `llvm_mca_mcpu`.")
    for pk, pv in (icr.get("disasm_patterns") or {}).items():
        try:
            re.compile(str(pv))
        except re.error as exc:
            errs.append(f"CONFIG_SSOT_INVALID: `intel_cpu/rungs.toml` `disasm_patterns.{pk}` invalid regex: {exc}")

    # 10) intel_cpu/isa_gates.toml
    icg = loaded["intel_cpu/isa_gates.toml"]
    if int(icg.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `intel_cpu/isa_gates.toml` `schema_version` must be 1 (got {icg.get('schema_version')!r}).")
    icg_rules = icg.get("rules") or {}
    valid_ops = {"eq", "ne", "le", "lt", "ge", "gt"}
    if not isinstance(icg_rules, dict) or not icg_rules:
        errs.append("CONFIG_SSOT_INVALID: `intel_cpu/isa_gates.toml` missing or empty `[rules]`.")
    else:
        for rname, rspec in icg_rules.items():
            if not isinstance(rspec, dict) or not str(rspec.get("field") or "").strip():
                errs.append(f"CONFIG_SSOT_INVALID: `intel_cpu/isa_gates.toml` `rules.{rname}` missing `field`.")
            if str((rspec or {}).get("op") or "") not in valid_ops:
                errs.append(f"CONFIG_SSOT_INVALID: `intel_cpu/isa_gates.toml` `rules.{rname}` invalid `op`.")
            if "threshold" not in (rspec or {}):
                errs.append(f"CONFIG_SSOT_INVALID: `intel_cpu/isa_gates.toml` `rules.{rname}` missing `threshold`.")

    # 11) xe/sanitize_backends.toml
    xsb = loaded["xe/sanitize_backends.toml"]
    if int(xsb.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/sanitize_backends.toml` `schema_version` must be 1 (got {xsb.get('schema_version')!r}).")
    if not isinstance(xsb.get("backends"), dict) or not xsb.get("backends"):
        errs.append("CONFIG_SSOT_INVALID: `xe/sanitize_backends.toml` missing or empty `[backends]`.")
    fpats = xsb.get("finding_patterns") or {}
    if not isinstance(fpats, dict) or not fpats:
        errs.append("CONFIG_SSOT_INVALID: `xe/sanitize_backends.toml` missing or empty `[finding_patterns]`.")
    else:
        for fk, fv in fpats.items():
            try:
                re.compile(str(fv))
            except re.error as exc:
                errs.append(f"CONFIG_SSOT_INVALID: `xe/sanitize_backends.toml` `finding_patterns.{fk}` invalid regex: {exc}")

    # 12) xe/gtpin_rules.toml
    xgt = loaded["xe/gtpin_rules.toml"]
    if int(xgt.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/gtpin_rules.toml` `schema_version` must be 1 (got {xgt.get('schema_version')!r}).")
    xgt_th = xgt.get("thresholds") or {}
    min_eff = float(xgt_th.get("min_simd_efficiency_pct", -1.0))
    if not (0.0 < min_eff <= 100.0):
        errs.append(f"CONFIG_SSOT_INVALID: `xe/gtpin_rules.toml` `thresholds.min_simd_efficiency_pct` must be in (0, 100] (got {min_eff!r}).")
    for pk, pv in (xgt.get("patterns") or {}).items():
        try:
            re.compile(str(pv))
        except re.error as exc:
            errs.append(f"CONFIG_SSOT_INVALID: `xe/gtpin_rules.toml` `patterns.{pk}` invalid regex: {exc}")

    # 13) xe/hygiene_rules.toml
    xh = loaded["xe/hygiene_rules.toml"]
    if int(xh.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `xe/hygiene_rules.toml` `schema_version` must be 1 (got {xh.get('schema_version')!r}).")
    xh_rules = xh.get("rules") or []
    if not isinstance(xh_rules, list) or not xh_rules:
        errs.append("CONFIG_SSOT_INVALID: `xe/hygiene_rules.toml` missing or empty `[[rules]]`.")
    for idx, rspec in enumerate(xh_rules):
        try:
            re.compile(str((rspec or {}).get("pattern") or ""))
        except re.error as exc:
            errs.append(f"CONFIG_SSOT_INVALID: `xe/hygiene_rules.toml` `rules[{idx}]` invalid regex: {exc}")


def resolve_prim_tag(tag: str, sm_num: int, wiring_cfg: dict[str, Any] | None = None) -> str:
    """Resolve `@variant` primitive placeholders against `kernel_wiring.toml` `[prim_variants]`."""
    if not tag.startswith("@"):
        return tag
    cfg = wiring_cfg if wiring_cfg is not None else load_kernel_wiring_cfg()
    spec = cfg["prim_variants"][tag[1:]]
    return str(spec["hi"] if sm_num >= int(spec["sm_ge"]) else spec["lo"])


def validate_skill_configs(skill_dir: Path) -> list[str]:
    """Fail-closed cross-file referential integrity check over `config/*.toml`."""
    cfg_dir = skill_dir / "config"
    if not cfg_dir.is_dir():
        return [f"CONFIG_SSOT_MISSING: `{cfg_dir}` directory does not exist."]
    errs: list[str] = []
    loaded: dict[str, dict[str, Any]] = {}
    for fname in REQUIRED_CONFIG_FILES:
        fp = cfg_dir / fname
        if not fp.is_file():
            errs.append(f"CONFIG_SSOT_MISSING: missing required config `config/{fname}`.")
            continue
        try:
            with fp.open("rb") as fh:
                loaded[fname] = tomllib.load(fh)
        except Exception as exc:
            errs.append(f"CONFIG_SSOT_PARSE_ERROR: `config/{fname}` failed to parse: {exc}")
    if errs:
        return errs

    dn = loaded["domains_and_naming.toml"]
    rg = loaded["cuda/rungs.toml"]
    cd = loaded["codecs.toml"]
    pp = loaded["profiles_and_perf.toml"]
    hp = loaded["cuda/hw_pipe_model.toml"]
    cn = loaded["cuda/candidates.toml"]
    qc = loaded["cuda/quant_catalog.toml"]
    kw = loaded["cuda/kernel_wiring.toml"]
    ab = loaded["abi_schema.toml"]
    br = loaded["bundle_roles.toml"]
    pg = loaded["pipeline_graph.toml"]
    xr = loaded["xe/rungs.toml"]
    xg = loaded["xe/isa_gates.toml"]

    from .codegen_core.config_loader import validate_backends_config

    errs.extend(validate_backends_config(skill_dir))
    _validate_abi_and_weight_codecs(ab, cd, qc, errs)
    _validate_bundle_roles(br, cd, pp, dn, errs)
    _validate_pipeline_graph(pg, errs)
    _validate_xe_configs(xr, xg, errs)
    _validate_extra_skill_configs(skill_dir, loaded, errs)

    # 0. Hardware pipe model & candidates schema checks
    hp_pipes = hp.get("pipes") or {}
    for req_sec in ("opcode_weights", "roofline_model", "perf_gate_thresholds", "pipes"):
        if not isinstance(hp.get(req_sec), dict) or not hp.get(req_sec):
            errs.append(f"CONFIG_SSOT_INVALID: `hw_pipe_model.toml` missing or empty `[{req_sec}]`.")
    for r_id in rg.get("rung_order") or ():
        if r_id not in hp_pipes:
            errs.append(f"CONFIG_SSOT_INVALID: `hw_pipe_model.toml` missing `[pipes.{r_id}]` for rung `{r_id}`.")
    for req_cn in ("imma", "non_imma"):
        if not isinstance(cn.get(req_cn), dict) or not cn.get(req_cn):
            errs.append(f"CONFIG_SSOT_INVALID: `candidates.toml` missing or empty `[{req_cn}]`.")
    def _walk_candidate_presets(node: Any, ctx: str) -> None:
        if isinstance(node, dict):
            if "threads" in node and (not isinstance(node["threads"], int) or node["threads"] <= 0 or node["threads"] % 32 != 0):
                errs.append(f"CONFIG_SSOT_INVALID: `candidates.toml` `{ctx}.threads` must be a positive multiple of 32 (got {node['threads']!r}).")
            if "max_regs" in node and (not isinstance(node["max_regs"], int) or node["max_regs"] <= 0):
                errs.append(f"CONFIG_SSOT_INVALID: `candidates.toml` `{ctx}.max_regs` must be > 0 (got {node['max_regs']!r}).")
            if "min_ctas" in node and (not isinstance(node["min_ctas"], int) or node["min_ctas"] <= 0):
                errs.append(f"CONFIG_SSOT_INVALID: `candidates.toml` `{ctx}.min_ctas` must be > 0 (got {node['min_ctas']!r}).")
            for k_c, v_c in node.items():
                if isinstance(v_c, (dict, list)):
                    _walk_candidate_presets(v_c, f"{ctx}.{k_c}")
        elif isinstance(node, list):
            for idx_c, item_c in enumerate(node):
                if isinstance(item_c, (dict, list)):
                    _walk_candidate_presets(item_c, f"{ctx}[{idx_c}]")
    _walk_candidate_presets(cn, "candidates")

    # 1. Domains & naming schema checks
    naming = dn.get("naming") or {}
    op_domains = dn.get("op_domains") or {}
    if not op_domains:
        errs.append("CONFIG_SSOT_INVALID: `domains_and_naming.toml` has empty `[op_domains]`.")
    forb_re = re.compile(
        r"(?:^|_)(?:" + "|".join(naming.get("forbidden_kernel_tokens") or ()) + r")(?:_|$)"
    ) if naming.get("forbidden_kernel_tokens") else None
    for op_k, dom_v in op_domains.items():
        if not isinstance(dom_v, str) or not re.match(r"^[a-z][a-z0-9_]*$", dom_v):
            errs.append(f"CONFIG_SSOT_INVALID: `[op_domains].{op_k}` has invalid domain `{dom_v}`.")
        elif forb_re and forb_re.search(dom_v):
            errs.append(f"CONFIG_SSOT_INVALID: `[op_domains].{op_k}` domain `{dom_v}` hits forbidden token.")

    # 2. Rungs & ISA feature bitmask cross-checks
    isa_bits = rg.get("isa_feature_bits") or {}
    rung_order = list(rg.get("rung_order") or [])
    rungs = rg.get("rungs") or {}
    if set(rung_order) != set(rungs.keys()) or not rung_order:
        errs.append("CONFIG_SSOT_INVALID: `rungs.toml` `rung_order` does not match `[rungs.*]` keys.")
    if len(set(isa_bits.values())) != len(isa_bits):
        errs.append("CONFIG_SSOT_INVALID: `rungs.toml` has duplicate bit positions in `[isa_feature_bits]`.")
    for r_id, spec in rungs.items():
        pr = str(spec.get("parent_rung") or "")
        if pr and pr not in rungs:
            errs.append(f"CONFIG_SSOT_INVALID: rung `{r_id}` parent_rung `{pr}` not in `[rungs]`.")
        for feat in spec.get("supported_isa_features") or ():
            if feat not in isa_bits:
                errs.append(f"CONFIG_SSOT_INVALID: rung `{r_id}` references unknown ISA feature `{feat}`.")
        for entry in spec.get("offline_matrix") or ():
            if str(entry.get("op") or "") not in op_domains:
                errs.append(f"CONFIG_SSOT_INVALID: rung `{r_id}` offline_matrix references unknown op `{entry.get('op')}`.")
    rung_isa_feats = rg.get("rung_isa_required_features") or {}
    qc_rung_isa_modes = {str(x) for x in (qc.get("modes") or {}).get("rung_isa") or ()}
    if set(rung_isa_feats.keys()) != qc_rung_isa_modes:
        errs.append(
            "CONFIG_SSOT_INVALID: `rungs.toml` `[rung_isa_required_features]` keys mismatch `quant_catalog.toml` `modes.rung_isa`."
        )
    for m_k, f_list in rung_isa_feats.items():
        if not isinstance(f_list, list) or not f_list:
            errs.append(f"CONFIG_SSOT_INVALID: `rung_isa_required_features.{m_k}` must be a non-empty list.")
            continue
        for feat in f_list:
            if str(feat) not in isa_bits:
                errs.append(f"CONFIG_SSOT_INVALID: `rung_isa_required_features.{m_k}` references unknown ISA feature `{feat}`.")

    # 3. Codecs referential integrity
    kv_order = list(cd.get("kv_codec_order") or [])
    kv_codecs = cd.get("kv_codecs") or {}
    if set(kv_order) != set(kv_codecs.keys()) or not kv_order:
        errs.append("CONFIG_SSOT_INVALID: `codecs.toml` `kv_codec_order` does not match `[kv_codecs.*]`.")
    for mode_k, cid in (cd.get("kv_mode_to_codec") or {}).items():
        if cid not in kv_codecs:
            errs.append(f"CONFIG_SSOT_INVALID: `kv_mode_to_codec.{mode_k}` maps to unknown KV codec `{cid}`.")

    # 4. Profiles, model traits, and live perf matrix referential integrity
    schema = (pp.get("model_traits") or {}).get("schema") or {}
    defaults = (pp.get("model_traits") or {}).get("defaults") or {}
    if set(schema.keys()) != set(defaults.keys()) or not schema:
        errs.append("CONFIG_SSOT_INVALID: `profiles_and_perf.toml` `model_traits.defaults` keys mismatch schema.")
    for k, v in defaults.items():
        if v not in (schema.get(k) or ()):
            errs.append(f"CONFIG_SSOT_INVALID: `model_traits.defaults.{k}={v}` not in schema {schema.get(k)}.")
    prof_order = list(pp.get("profile_order") or [])
    prof_reqs = pp.get("profile_requirements") or {}
    if set(prof_order) != set(prof_reqs.keys()) or not prof_order:
        errs.append("CONFIG_SSOT_INVALID: `profiles_and_perf.toml` `profile_order` does not match `[profile_requirements]`.")
    for p_name, reqs in prof_reqs.items():
        for req in reqs:
            for op_k in req.get("ops") or ():
                if op_k not in op_domains:
                    errs.append(f"CONFIG_SSOT_INVALID: `profile_requirements.{p_name}` references unknown op `{op_k}`.")
    for row in pp.get("live_perf_roles") or ():
        if str(row.get("profile") or "") not in prof_reqs:
            errs.append(f"CONFIG_SSOT_INVALID: `live_perf_roles` references unknown profile `{row.get('profile')}`.")
        if str(row.get("op") or "") not in op_domains:
            errs.append(f"CONFIG_SSOT_INVALID: `live_perf_roles` references unknown op `{row.get('op')}`.")

    # 5. Quant catalog referential integrity
    qc_ops = {str(x) for x in qc.get("supported_ops") or ()}
    if not qc_ops or qc_ops != set(op_domains.keys()):
        errs.append("CONFIG_SSOT_INVALID: `quant_catalog.toml` `supported_ops` mismatches `domains_and_naming.toml` `[op_domains]`.")
    cat_ops = qc.get("catalog_ops") or {}
    if set(cat_ops.keys()) != qc_ops:
        errs.append("CONFIG_SSOT_INVALID: `quant_catalog.toml` `[catalog_ops]` keys mismatch `supported_ops`.")
    if not isinstance(qc.get("catalog_meta"), dict) or not qc.get("catalog_meta"):
        errs.append("CONFIG_SSOT_INVALID: `quant_catalog.toml` missing or empty `[catalog_meta]`.")
    for ent in qc.get("engine_kernel_contract") or ():
        for op_k in ent.get("ops") or ():
            if str(op_k) not in qc_ops:
                errs.append(
                    f"CONFIG_SSOT_INVALID: `engine_kernel_contract.{ent.get('capability')}` references unknown op `{op_k}`."
                )
        for cid in ent.get("required_kv_codecs") or ():
            if str(cid) not in kv_codecs:
                errs.append(
                    f"CONFIG_SSOT_INVALID: `engine_kernel_contract.{ent.get('capability')}` references unknown KV codec `{cid}`."
                )
        for r_id in ent.get("target_rungs") or ():
            if str(r_id) not in rungs:
                errs.append(
                    f"CONFIG_SSOT_INVALID: `engine_kernel_contract.{ent.get('capability')}` references unknown rung `{r_id}`."
                )

    # 6. Kernel wiring referential integrity (cross-checks on-disk templates when `templates/` is present)
    prim_vars = kw.get("prim_variants") or {}
    for op_k, cuh_f in (kw.get("op_default_cuh") or {}).items():
        if str(op_k) not in qc_ops:
            errs.append(f"CONFIG_SSOT_INVALID: `kernel_wiring.toml` `[op_default_cuh].{op_k}` is not in `supported_ops`.")
        if not str(cuh_f).endswith(".cuh"):
            errs.append(f"CONFIG_SSOT_INVALID: `kernel_wiring.toml` `[op_default_cuh].{op_k}` invalid header `{cuh_f}`.")
    for r_key, r_spec in (kw.get("direct_routes") or {}).items():
        op_k = str(r_key).split(".", 1)[0]
        if op_k not in qc_ops:
            errs.append(f"CONFIG_SSOT_INVALID: `kernel_wiring.toml` route `{r_key}` references unknown op `{op_k}`.")
        for ptag in r_spec.get("primitives") or ():
            ps = str(ptag)
            if ps.startswith("@") and ps[1:] not in prim_vars:
                errs.append(f"CONFIG_SSOT_INVALID: `kernel_wiring.toml` route `{r_key}` references unknown prim variant `{ps}`.")

    tpl_dir = skill_dir / "templates"
    if tpl_dir.is_dir():
        cuda_dir = tpl_dir / "backends" / "cuda"
        if not cuda_dir.is_dir():
            cuda_dir = tpl_dir / "cuda"
        prim_path = cuda_dir / "arch_primitives.cuh"
        prim_tags: set[str] = set()
        if prim_path.is_file():
            prim_tags = set(
                re.findall(r"^\s*//\s*@prim:begin\s+(\S+)", prim_path.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
            )
        sec_tags_by_file: dict[str, set[str]] = {}

        def _check_cuh_sec(skel_f: str, sec_t: str, ctx: str) -> None:
            if not (cuda_dir / skel_f).is_file():
                errs.append(f"CONFIG_SSOT_INVALID: `{ctx}` references missing CUDA template `templates/cuda/{skel_f}`.")
                return
            if skel_f not in sec_tags_by_file:
                sec_tags_by_file[skel_f] = set(
                    re.findall(
                        r"^\s*//\s*@section:begin\s+(\S+)",
                        (cuda_dir / skel_f).read_text(encoding="utf-8", errors="replace"),
                        re.MULTILINE,
                    )
                )
            if sec_t not in sec_tags_by_file[skel_f]:
                errs.append(f"CONFIG_SSOT_INVALID: `{ctx}` references missing `@section {sec_t}` in `{skel_f}`.")

        def _check_prim(tag_s: str, ctx: str) -> None:
            if tag_s.startswith("@"):
                if tag_s[1:] not in prim_vars:
                    errs.append(f"CONFIG_SSOT_INVALID: `{ctx}` references unknown `@prim` variant `{tag_s}`.")
            elif prim_tags and tag_s not in prim_tags:
                errs.append(f"CONFIG_SSOT_INVALID: `{ctx}` references missing `@prim {tag_s}` in `arch_primitives.cuh`.")

        for k_p, deps in (kw.get("prim_deps") or {}).items():
            _check_prim(str(k_p), f"prim_deps.{k_p}")
            for d_p in deps or ():
                _check_prim(str(d_p), f"prim_deps.{k_p}")
        for v_k, v_sp in prim_vars.items():
            _check_prim(str(v_sp.get("hi") or ""), f"prim_variants.{v_k}.hi")
            _check_prim(str(v_sp.get("lo") or ""), f"prim_variants.{v_k}.lo")
        for sf_k, p_nm in (kw.get("scale_fmt_prims") or {}).items():
            _check_prim(str(p_nm), f"scale_fmt_prims.{sf_k}")
        for kb_k, p_nm in (kw.get("kv_bit_prims") or {}).items():
            _check_prim(str(p_nm), f"kv_bit_prims.{kb_k}")
        for op_k, cuh_f in (kw.get("op_default_cuh") or {}).items():
            if not (cuda_dir / str(cuh_f)).is_file():
                errs.append(f"CONFIG_SSOT_INVALID: `op_default_cuh.{op_k}` missing `templates/cuda/{cuh_f}`.")

        rt_tmpl_tags: set[str] = set()
        for rt_dir in (tpl_dir / "common" / "runtime", cuda_dir / "runtime", tpl_dir / "runtime"):
            if rt_dir.is_dir():
                for rp in rt_dir.glob("*.tmpl"):
                    rt_tmpl_tags.update(re.findall(r"@tmpl:begin\s+(\S+)", rp.read_text(encoding="utf-8", errors="replace")))
        bench_dir = cuda_dir / "bench" if (cuda_dir / "bench").is_dir() else (tpl_dir / "bench")
        bench_tmpl_tags: set[str] = set()
        if bench_dir.is_dir():
            for bp in bench_dir.glob("*.tmpl"):
                bench_tmpl_tags.update(re.findall(r"@tmpl:begin\s+(\S+)", bp.read_text(encoding="utf-8", errors="replace")))

        for r_key, r_spec in (kw.get("direct_routes") or {}).items():
            cuh_f = str(r_spec.get("cuh") or "")
            if cuh_f and not (cuda_dir / cuh_f).is_file():
                errs.append(f"CONFIG_SSOT_INVALID: `direct_routes.{r_key}` missing `templates/cuda/{cuh_f}`.")
            for sec_pair in list(r_spec.get("sections") or ()) + list(r_spec.get("split_sections") or ()):
                _check_cuh_sec(str(sec_pair[0]), str(sec_pair[1]), f"direct_routes.{r_key}")
            for p_nm in r_spec.get("primitives") or ():
                _check_prim(str(p_nm), f"direct_routes.{r_key}")
            ws = str(r_spec.get("wrapper_section") or "")
            if ws and rt_tmpl_tags and ws not in rt_tmpl_tags:
                errs.append(f"CONFIG_SSOT_INVALID: `direct_routes.{r_key}` missing wrapper `@tmpl {ws}`.")
            bs = str(r_spec.get("bench_section") or "")
            if bs and bench_dir.is_dir() and not (bench_dir / bs).is_file() and bs not in bench_tmpl_tags:
                errs.append(f"CONFIG_SSOT_INVALID: `direct_routes.{r_key}` missing bench target `{bs}`.")
        for q_k, s_nm in (kw.get("planar_imma_sections") or {}).items():
            _check_cuh_sec("skel_planar_imma.cuh", str(s_nm), f"planar_imma_sections.{q_k}")
        for q_k, p_list in (kw.get("ext_gemv_prims") or {}).items():
            for p_nm in p_list or ():
                _check_prim(str(p_nm), f"ext_gemv_prims.{q_k}")
        for q_k, s_nm in (kw.get("ext_gemv_leaf_section") or {}).items():
            _check_cuh_sec("skel_gemv_formats.cuh", str(s_nm), f"ext_gemv_leaf_section.{q_k}")
        for a_k, ws in (kw.get("wrapper_anchors") or {}).items():
            if ws and rt_tmpl_tags and str(ws) not in rt_tmpl_tags:
                errs.append(f"CONFIG_SSOT_INVALID: `wrapper_anchors.{a_k}` missing wrapper `@tmpl {ws}`.")
        for tbl_name in ("classic_gemv_routes", "modern_gemv_routes", "gguf_gemv_routes", "engine_static_routes", "swapab_w_routes", "vdict_swapab_routes", "s4_w_routes", "norm_quant_routes"):
            for r_k, r_sp in (kw.get(tbl_name) or {}).items():
                for sec_pair in r_sp.get("sections") or ():
                    if str(sec_pair[1]).startswith("@"):
                        continue
                    _check_cuh_sec(str(sec_pair[0]), str(sec_pair[1]), f"{tbl_name}.{r_k}")
                for p_nm in list(r_sp.get("primitives") or ()) + list(r_sp.get("extra_prims") or ()):
                    _check_prim(str(p_nm), f"{tbl_name}.{r_k}")
        for q_k, g_sp in (kw.get("gguf_imma_routes") or {}).items():
            for h_sec in g_sp.get("helpers") or ():
                _check_cuh_sec("skel_gguf_quants.cuh", str(h_sec), f"gguf_imma_routes.{q_k}")
            _check_cuh_sec("skel_gguf_quants.cuh", str(g_sp.get("core") or ""), f"gguf_imma_routes.{q_k}")
            if g_sp.get("add_codec"):
                _check_cuh_sec("skel_gguf_quants.cuh", f"gguf_codec_{q_k}", f"gguf_imma_routes.{q_k}")
            for p_nm in g_sp.get("extra_prims") or ():
                _check_prim(str(p_nm), f"gguf_imma_routes.{q_k}")
        for q_k, p_sp in (kw.get("planar_imma_routes") or {}).items():
            for s_nm in [*list(p_sp.get("pre_sections") or ()), str(p_sp.get("core_section") or "")]:
                _check_cuh_sec("skel_planar_imma.cuh", str(s_nm), f"planar_imma_routes.{q_k}")
            for p_nm in p_sp.get("extra_prims") or ():
                _check_prim(str(p_nm), f"planar_imma_routes.{q_k}")
        for q_k, c_sp in (kw.get("classic_imma_routes") or {}).items():
            for sec_pair in list(c_sp.get("b_sm80") or ()) + list(c_sp.get("b_sm75") or ()):
                _check_cuh_sec(str(sec_pair[0]), str(sec_pair[1]), f"classic_imma_routes.{q_k}")
            for s_nm in c_sp.get("scaler") or ():
                _check_cuh_sec("skel_imma_gemm.cuh", str(s_nm), f"classic_imma_routes.{q_k}")
            for p_nm in c_sp.get("extra_prims") or ():
                _check_prim(str(p_nm), f"classic_imma_routes.{q_k}")
        for sf_k, sf_sp in (kw.get("kv_scale_info") or {}).items():
            _check_prim(str(sf_sp.get("decode") or ""), f"kv_scale_info.{sf_k}.decode")
            for p_nm in sf_sp.get("pair") or ():
                _check_prim(str(p_nm), f"kv_scale_info.{sf_k}.pair")
        for tbl_list in ("kv_pack_prims", "fitq2_fam_prims", "out_epi_prims"):
            for k_nm, p_list in (kw.get(tbl_list) or {}).items():
                for p_nm in p_list or ():
                    _check_prim(str(p_nm), f"{tbl_list}.{k_nm}")
        for oe_k, s_nm in (kw.get("out_epi_act_section") or {}).items():
            _check_cuh_sec("skel_imma_swapab.cuh", str(s_nm), f"out_epi_act_section.{oe_k}")
        for tbl_p in ("io_dtype_prims", "op_primitive_sets"):
            for k_nm, p_list in (kw.get(tbl_p) or {}).items():
                for p_nm in p_list or ():
                    _check_prim(str(p_nm), f"{tbl_p}.{k_nm}")
        for tbl_s in ("op_section_sets", "swapab_epilogue_sections"):
            for k_nm, s_pairs in (kw.get(tbl_s) or {}).items():
                for sec_pair in s_pairs or ():
                    _check_cuh_sec(str(sec_pair[0]), str(sec_pair[1]), f"{tbl_s}.{k_nm}")

    return errs

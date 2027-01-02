"""Template-driven C11/C++20 ABI header and codec/requant table generator."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .codegen_core import resolve_template_dir
from .config_loader import _C_FIELD_ALIGN, load_abi_schema_cfg, load_codecs_cfg, load_quant_catalog_cfg

_RUNTIME_TMPL_DIR = resolve_template_dir("common_runtime")
_RUST_BIND_TMPL_DIR = resolve_template_dir("common_bindings") / "rust"
_PY_BIND_TMPL_DIR = resolve_template_dir("common_bindings") / "python"

_ALL_HEADER_CONST_GROUPS: tuple[tuple[str, str], ...] = (
    ("dtype", "CG_DTYPE"),
    ("basis", "CG_BASIS"),
    ("layout", "CG_LAYOUT"),
    ("scale_fmt", "CG_SCALE_FMT"),
    ("codec_flag", "CG_CODEC_FLAG"),
    ("edge", "CG_EDGE"),
    ("edge_flag", "CG_EDGE_FLAG"),
    ("requant_flag", "CG_REQUANT"),
    ("holdout_flag", "CG_HOLDOUT"),
    ("hessian_flag", "CG_HESSIAN"),
    ("plan_flag", "CG_PLAN"),
    ("err", "CG_ERR"),
)

_RUST_TYPE_MAP: dict[str, str] = {
    "uint8_t": "u8",
    "int8_t": "i8",
    "uint16_t": "u16",
    "int16_t": "i16",
    "uint32_t": "u32",
    "int32_t": "i32",
    "uint64_t": "u64",
    "int64_t": "i64",
    "float": "f32",
    "double": "f64",
}

_PY_CTYPES_MAP: dict[str, str] = {
    "uint8_t": "ctypes.c_uint8",
    "int8_t": "ctypes.c_int8",
    "uint16_t": "ctypes.c_uint16",
    "int16_t": "ctypes.c_int16",
    "uint32_t": "ctypes.c_uint32",
    "int32_t": "ctypes.c_int32",
    "uint64_t": "ctypes.c_uint64",
    "int64_t": "ctypes.c_int64",
    "float": "ctypes.c_float",
    "double": "ctypes.c_double",
}

_CODEC_HEADER_CONST_GROUPS: tuple[tuple[str, str], ...] = (
    ("dtype", "CG_DTYPE"),
    ("basis", "CG_BASIS"),
    ("layout", "CG_LAYOUT"),
    ("scale_fmt", "CG_SCALE_FMT"),
    ("codec_flag", "CG_CODEC_FLAG"),
    ("err", "CG_ERR"),
)

_REQUANT_HEADER_CONST_GROUPS: tuple[tuple[str, str], ...] = (
    ("edge", "CG_EDGE"),
    ("edge_flag", "CG_EDGE_FLAG"),
    ("requant_flag", "CG_REQUANT"),
    ("holdout_flag", "CG_HOLDOUT"),
    ("hessian_flag", "CG_HESSIAN"),
    ("plan_flag", "CG_PLAN"),
)


def _read_template(filename: str) -> str:
    return (_RUNTIME_TMPL_DIR / filename).read_text(encoding="utf-8")


def _format_const_groups(
    constants: dict[str, Any],
    groups: tuple[tuple[str, str], ...],
) -> str:
    lines: list[str] = []
    for sec, prefix in groups:
        tbl = constants.get(sec) or {}
        for key, val in tbl.items():
            ival = int(val)
            if ival < 0:
                lines.append(f"#define {prefix}_{key} ({ival})")
            else:
                lines.append(f"#define {prefix}_{key} {ival}u")
        lines.append("")
    return "\n".join(lines).rstrip()


def _format_structs_and_asserts(
    schema: dict[str, Any],
    header_tag: str,
    assert_macro: str,
) -> tuple[str, str]:
    structs = schema["structs"]
    s_lines: list[str] = []
    a_lines: list[str] = []
    for sname in schema["struct_order"]:
        spec = structs[sname]
        if spec["header"] != header_tag:
            continue
        s_lines.append(f"typedef struct {sname} {{")
        for fld in spec["fields"]:
            s_lines.append(f"    {fld['type']} {fld['name']};")
        s_lines.append(f"}} {sname};")
        s_lines.append("")
        sz = int(spec["size_bytes"])
        a_lines.append(f'{assert_macro}(sizeof({sname}) == {sz}u, "{sname} size mismatch");')
        a_lines.append(f'{assert_macro}(offsetof({sname}, struct_size) == 0u, "{sname}.struct_size offset");')
        a_lines.append(f'{assert_macro}(offsetof({sname}, abi_version) == 4u, "{sname}.abi_version offset");')
    return "\n".join(s_lines).rstrip(), "\n".join(a_lines).rstrip()


def render_cg_codec_abi_h(config_dir: Path | None = None) -> str:
    """Render `cg_codec_abi.h` from `templates/runtime/cg_codec_abi.h.tmpl` and `config/abi_schema.toml`."""
    schema = load_abi_schema_cfg(config_dir)
    tmpl = _read_template("cg_codec_abi.h.tmpl")
    consts = _format_const_groups(schema["constants"], _CODEC_HEADER_CONST_GROUPS)
    structs_c, asserts_c = _format_structs_and_asserts(schema, "codec", "CG_CODEC_STATIC_ASSERT")
    return (
        tmpl.replace("@@ABI_VERSION@@", str(int(schema["abi_version"])))
        .replace("@@CODEC_CONSTANTS@@", consts)
        .replace("@@CODEC_STRUCTS@@", structs_c)
        .replace("@@CODEC_ASSERTS@@", asserts_c)
    )


def render_cg_requant_abi_h(config_dir: Path | None = None) -> str:
    """Render `cg_requant_abi.h` from `templates/runtime/cg_requant_abi.h.tmpl` and `config/abi_schema.toml`."""
    schema = load_abi_schema_cfg(config_dir)
    codecs_cfg = load_codecs_cfg(config_dir)
    near_sqnr = float(codecs_cfg["requant_rules"]["near_lossless_min_sqnr_db"])
    tmpl = _read_template("cg_requant_abi.h.tmpl")
    consts = _format_const_groups(schema["constants"], _REQUANT_HEADER_CONST_GROUPS)
    structs_c, asserts_c = _format_structs_and_asserts(schema, "requant", "CG_REQUANT_STATIC_ASSERT")
    return (
        tmpl.replace("@@REQUANT_CONSTANTS@@", consts)
        .replace("@@NEAR_LOSSLESS_MIN_SQNR_DB@@", f"{near_sqnr:.1f}")
        .replace("@@REQUANT_STRUCTS@@", structs_c)
        .replace("@@REQUANT_ASSERTS@@", asserts_c)
    )


def _tier_index(tier_name: str, tier_order: list[str]) -> int:
    return tier_order.index(tier_name)


def render_cg_codec_table_c(config_dir: Path | None = None) -> str:
    """Render `cg_codec_table.c` from `templates/runtime/cg_codec_table.c.tmpl` and `config/codecs.toml`."""
    codecs_cfg = load_codecs_cfg(config_dir)
    rr = codecs_cfg["requant_rules"]
    tier_order = [str(x) for x in rr["tier_order"]]
    two_pass = {str(x) for x in rr.get("two_pass_codecs") or ()}
    wc = codecs_cfg["weight_codecs"]
    tmpl = _read_template("cg_codec_table.c.tmpl")

    rows: list[str] = []
    for name, sp in sorted(wc.items(), key=lambda kv: int(kv[1]["codec_id"])):
        tier_i = _tier_index(str(sp["tier"]), tier_order)
        asym_i = 1 if bool(sp["is_asymmetric"]) else 0
        tp_i = 1 if name in two_pass else 0
        rows.append(
            f'    {{ "{name}", {{ (uint32_t)sizeof(CgCodecInfo), CG_CODEC_ABI_VERSION, '
            f"{int(sp['codec_id'])}u, {int(sp['bpw_x1000'])}u, "
            f"{int(sp['block_elems'])}, {int(sp['block_bytes'])}, "
            f"{int(sp['slab_row_align'])}, {int(sp['k_align'])}, {int(sp['align_bytes'])}, "
            f"CG_BASIS_{sp['required_basis']}, CG_LAYOUT_{sp['default_layout']}, "
            f"{int(sp['supported_layouts_mask'])}u, {int(sp['aux_streams_mask'])}u, "
            f"{int(sp['min_sm'])}, {int(sp.get('flags', 0))}u, 0u }}, "
            f"{tier_i}u, {asym_i}u, {tp_i}u, 0u, 0u }},"
        )
    return tmpl.replace("@@CODEC_TABLE_ROWS@@", "\n".join(rows))


def _format_pair_rows(pairs: list[list[str]], wc: dict[str, Any]) -> str:
    rows: list[str] = []
    for src_n, dst_n in pairs:
        rows.append(f"    {{ {int(wc[src_n]['codec_id'])}u, {int(wc[dst_n]['codec_id'])}u }},")
    return "\n".join(rows)


def _tier_mask(tier_names: list[str], tier_order: list[str]) -> int:
    mask = 0
    for tn in tier_names:
        mask |= 1 << _tier_index(str(tn), tier_order)
    return mask


def _format_tier_pair_rows(pairs: list[list[str]], tier_order: list[str]) -> str:
    rows: list[str] = []
    for st, dt in pairs:
        rows.append(f"    {{ {_tier_index(str(st), tier_order)}u, {_tier_index(str(dt), tier_order)}u }},")
    return "\n".join(rows)


def render_cg_requant_table_c(config_dir: Path | None = None) -> str:
    """Render `cg_requant_table.c` from `templates/runtime/cg_requant_table.c.tmpl` and `config/codecs.toml`."""
    codecs_cfg = load_codecs_cfg(config_dir)
    rr = codecs_cfg["requant_rules"]
    tier_order = [str(x) for x in rr["tier_order"]]
    two_pass = {str(x) for x in rr.get("two_pass_codecs") or ()}
    wc = codecs_cfg["weight_codecs"]
    tmpl = _read_template("cg_requant_table.c.tmpl")

    tier_rows: list[str] = []
    for name, sp in sorted(wc.items(), key=lambda kv: int(kv[1]["codec_id"])):
        tier_i = _tier_index(str(sp["tier"]), tier_order)
        asym_i = 1 if bool(sp["is_asymmetric"]) else 0
        tp_i = 1 if name in two_pass else 0
        tier_rows.append(f"    {{ {int(sp['codec_id'])}u, {tier_i}u, {asym_i}u, {tp_i}u, 0u }},")

    max_src_tier = _tier_index(str(rr["safe_downquant_max_src_tier"]), tier_order)
    dq_src_mask = _tier_mask(list(rr["double_quant_fp8_src_tiers"]), tier_order)
    dq_dst_mask = _tier_mask(list(rr["double_quant_fp8_dst_tiers"]), tier_order)
    asym_mask = _tier_mask(list(rr["asym_preferred_tiers"]), tier_order)
    coarsen_lossy = 1 if bool(rr["group_coarsen_is_lossy"]) else 0
    idem_flag = str(rr["idempotent_same_basis_layout_flag"])
    return (
        tmpl.replace("@@CODEC_TIER_ROWS@@", "\n".join(tier_rows))
        .replace("@@ENTROPY_LOSSLESS_ROWS@@", _format_pair_rows(rr["entropy_lossless_pairs"], wc))
        .replace("@@LOSSLESS_REPACK_ROWS@@", _format_pair_rows(rr["lossless_repack_edges"], wc))
        .replace("@@ZERO_REPACK_PEEL_ROWS@@", _format_pair_rows(rr["zero_repack_peel_edges"], wc))
        .replace("@@NEAR_LOSSLESS_REPACK_ROWS@@", _format_pair_rows(rr["near_lossless_repack_edges"], wc))
        .replace("@@HESSIAN_REQ_TIER_PAIRS_ROWS@@", _format_tier_pair_rows(rr["hessian_required_tier_pairs"], tier_order))
        .replace("@@HESSIAN_BPW_LT_X1000@@", str(int(rr["hessian_required_bpw_lt_x1000"])))
        .replace("@@SAFE_DOWNQUANT_MAX_SRC_TIER@@", str(max_src_tier))
        .replace("@@DOUBLE_QUANT_FP8_SRC_TIER_MASK@@", str(dq_src_mask))
        .replace("@@DOUBLE_QUANT_FP8_DST_TIER_MASK@@", str(dq_dst_mask))
        .replace("@@ASYM_PREFERRED_TIER_MASK@@", str(asym_mask))
        .replace("@@GROUP_COARSEN_IS_LOSSY@@", str(coarsen_lossy))
        .replace("@@IDEMPOTENT_FLAG@@", idem_flag)
    )


def _field_offsets(fields: list[dict[str, Any]]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    off = 0
    for fld in fields:
        fsz, fal = _C_FIELD_ALIGN[str(fld["type"])]
        if off % fal != 0:
            off += fal - (off % fal)
        out.append((str(fld["name"]), off))
        off += fsz
    return out


def render_cg_ffi_rs(config_dir: Path | None = None) -> str:
    """Render zero-dep Rust 2024 FFI bindings from `templates/bindings/rust/cg_ffi.rs.tmpl`."""
    schema = load_abi_schema_cfg(config_dir)
    tmpl = (_RUST_BIND_TMPL_DIR / "cg_ffi.rs.tmpl").read_text(encoding="utf-8")
    consts = schema["constants"]
    c_lines: list[str] = []
    for sec, prefix in _ALL_HEADER_CONST_GROUPS:
        rs_ty = "i32" if sec == "err" else "u32"
        for key, val in (consts.get(sec) or {}).items():
            c_lines.append(f"pub const {prefix}_{key}: {rs_ty} = {int(val)};")
        c_lines.append("")
    s_lines: list[str] = []
    a_lines: list[str] = []
    structs = schema["structs"]
    for sname in schema["struct_order"]:
        spec = structs[sname]
        s_lines.append("#[repr(C)]")
        s_lines.append("#[derive(Debug, Clone, Copy, Default, PartialEq)]")
        s_lines.append(f"pub struct {sname} {{")
        for fld in spec["fields"]:
            s_lines.append(f"    pub {fld['name']}: {_RUST_TYPE_MAP[str(fld['type'])]},")
        s_lines.append("}")
        s_lines.append("")
        sz = int(spec["size_bytes"])
        a_lines.append(f"const _: () = assert!(size_of::<{sname}>() == {sz});")
        for fname, foff in _field_offsets(spec["fields"]):
            a_lines.append(f"const _: () = assert!(offset_of!({sname}, {fname}) == {foff});")
    return (
        tmpl.replace("@@ABI_VERSION@@", str(int(schema["abi_version"])))
        .replace("@@RUST_CONSTANTS@@", "\n".join(c_lines).rstrip())
        .replace("@@RUST_STRUCTS@@", "\n".join(s_lines).rstrip())
        .replace("@@RUST_ASSERTS@@", "\n".join(a_lines).rstrip())
    )


def render_cg_codec_ffi_py(config_dir: Path | None = None) -> str:
    """Render stdlib Python ctypes codec ABI bindings from `templates/bindings/python/cg_codec_ffi.py.tmpl`."""
    schema = load_abi_schema_cfg(config_dir)
    tmpl = (_PY_BIND_TMPL_DIR / "cg_codec_ffi.py.tmpl").read_text(encoding="utf-8")
    consts = schema["constants"]
    c_lines: list[str] = []
    for sec, prefix in _ALL_HEADER_CONST_GROUPS:
        for key, val in (consts.get(sec) or {}).items():
            c_lines.append(f"{prefix}_{key} = {int(val)}")
        c_lines.append("")
    s_lines: list[str] = []
    a_lines: list[str] = []
    structs = schema["structs"]
    for sname in schema["struct_order"]:
        spec = structs[sname]
        s_lines.append(f"class {sname}(ctypes.Structure):")
        s_lines.append("    _fields_ = [")
        for fld in spec["fields"]:
            s_lines.append(f'        ("{fld["name"]}", {_PY_CTYPES_MAP[str(fld["type"])]}),')
        s_lines.append("    ]")
        s_lines.append("")
        s_lines.append("")
        sz = int(spec["size_bytes"])
        a_lines.append(f"assert ctypes.sizeof({sname}) == {sz}")
        for fname, foff in _field_offsets(spec["fields"]):
            a_lines.append(f"assert {sname}.{fname}.offset == {foff}")
    return (
        tmpl.replace("@@ABI_VERSION@@", str(int(schema["abi_version"])))
        .replace("@@PY_CONSTANTS@@", "\n".join(c_lines).rstrip())
        .replace("@@PY_STRUCTS@@", "\n".join(s_lines).rstrip())
        .replace("@@PY_ASSERTS@@", "\n".join(a_lines).rstrip())
    )


def render_cg_requant_plan_c(config_dir: Path | None = None) -> str:
    """Render `cg_requant_plan.c` from `templates/runtime/cg_requant_plan.c.tmpl` and `config/codecs.toml`."""
    codecs_cfg = load_codecs_cfg(config_dir)
    rr = codecs_cfg["requant_rules"]
    pf = codecs_cfg["plan_tops_floors"]
    tier_order = [str(x) for x in rr["tier_order"]]
    l24_set = {str(x) for x in pf.get("l24_codecs") or ()}
    wc = codecs_cfg["weight_codecs"]
    tmpl = _read_template("cg_requant_plan.c.tmpl")

    meta_rows: list[str] = []
    for name, sp in sorted(wc.items(), key=lambda kv: int(kv[1]["codec_id"])):
        tier_i = _tier_index(str(sp["tier"]), tier_order)
        asym_i = 1 if bool(sp["is_asymmetric"]) else 0
        l24_i = 1 if name in l24_set else 0
        meta_rows.append(f"    {{ {int(sp['codec_id'])}u, {tier_i}u, {asym_i}u, {l24_i}u, 0u }},")

    dom_rows: list[str] = []
    for dom_a, dom_b in pf.get("dominated_pairs") or ():
        dom_rows.append(f"    {{ {int(wc[dom_a]['codec_id'])}u, {int(wc[dom_b]['codec_id'])}u }},")

    asym_mask = _tier_mask(list(pf["asym_penalty_tiers"]), tier_order)
    return (
        tmpl.replace("@@PLAN_CODEC_META_ROWS@@", "\n".join(meta_rows))
        .replace("@@PLAN_DOMINATED_ROWS@@", "\n".join(dom_rows))
        .replace("@@PLAN_SYM_MSE_PENALTY@@", str(float(pf["sym_mse_penalty"])))
        .replace("@@PLAN_ASYM_PENALTY_TIER_MASK@@", str(asym_mask))
        .replace("@@PLAN_L24_EAR_BONUS@@", str(float(pf["l24_ear_bonus"])))
        .replace("@@PLAN_L24_MAX_DIM@@", str(int(pf["l24_max_dim"])))
    )


def render_cg_moe_mixed_exec_c() -> str:
    """Render `cg_moe_mixed_exec.c` from `templates/runtime/cg_moe_mixed_exec.c.tmpl`."""
    return _read_template("cg_moe_mixed_exec.c.tmpl")


def render_cg_cpu_exec_sources(config_dir: Path | None = None) -> dict[str, str]:
    """Render the 4 separate Pure-C11 CPU SIMD fallback translation units."""
    wc = load_codecs_cfg(config_dir)["weight_codecs"]
    fq_specs = load_quant_catalog_cfg(config_dir)["fitq2_specs"]
    fq_rows: list[tuple[int, str]] = []
    for name, vals in fq_specs.items():
        if name not in wc:
            continue
        cid = int(wc[name]["codec_id"])
        fam, vec, bits_l, shift_k, wc_w, wf_w, f_bits, f_sc, f_delta, c256, unit_hex = (int(v) for v in vals[:11])
        row = (
            f"    {{ {cid}u, {fam}, {vec}, {bits_l}, {shift_k}, {wc_w}, {wf_w}, "
            f"{f_bits}, {f_sc}, {f_delta}, {c256}, 0x{unit_hex:08X}u }},"
        )
        fq_rows.append((cid, row))
    fq_rows.sort(key=lambda item: item[0])
    scalar_src = _read_template("cg_cpu_exec_scalar.c.tmpl").replace(
        "@@FITQ2_SPEC_ROWS@@",
        "\n".join(row for _, row in fq_rows),
    )
    return {
        "cg_cpu_exec_scalar.c": scalar_src,
        "cg_cpu_exec_avx2.c": _read_template("cg_cpu_exec_avx2.c.tmpl"),
        "cg_cpu_exec_avx512.c": _read_template("cg_cpu_exec_avx512.c.tmpl"),
        "cg_cpu_exec_neon.c": _read_template("cg_cpu_exec_neon.c.tmpl"),
    }


def render_cg_requant_exec_c(config_dir: Path | None = None) -> str:
    """Render `cg_requant_exec.c` from `templates/runtime/cg_requant_exec.c.tmpl` and `config/codecs.toml`."""
    codecs_cfg = load_codecs_cfg(config_dir)
    rr = codecs_cfg["requant_rules"]
    tier_order = [str(x) for x in rr["tier_order"]]
    two_pass = {str(x) for x in rr.get("two_pass_codecs") or ()}
    wc = codecs_cfg["weight_codecs"]
    tmpl = _read_template("cg_requant_exec.c.tmpl")

    tier_rows: list[str] = []
    for name, sp in sorted(wc.items(), key=lambda kv: int(kv[1]["codec_id"])):
        tier_i = _tier_index(str(sp["tier"]), tier_order)
        asym_i = 1 if bool(sp["is_asymmetric"]) else 0
        tp_i = 1 if name in two_pass else 0
        tier_rows.append(f"    {{ {int(sp['codec_id'])}u, {tier_i}u, {asym_i}u, {tp_i}u, 0u }},")

    supported_dst = [str(x) for x in rr.get("supported_dst_codecs") or ()]
    dst_cases = "\n".join(
        f"        case {int(wc[cname]['codec_id'])}u:"
        for cname in supported_dst
        if cname in wc
    )

    return (
        tmpl.replace("@@CODEC_TIER_ROWS@@", "\n".join(tier_rows))
        .replace("@@REQ_SUPPORTED_DST_CASES@@", dst_cases)
        .replace("@@TIER_T3_INDEX@@", str(_tier_index("T3", tier_order)))
        .replace("@@TIER_T4_INDEX@@", str(_tier_index("T4", tier_order)))
        .replace("@@TIER_T5_INDEX@@", str(_tier_index("T5", tier_order)))
        .replace("@@TIER_T6_INDEX@@", str(_tier_index("T6", tier_order)))
    )

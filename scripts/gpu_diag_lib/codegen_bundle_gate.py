"""Fail-closed contract gate for `cg_bundle_v2` multi-rung portable CUDA bundles (`gpu_diag.py bundle-verify`).

Thin facade over `codegen_bundle_gate_parts/{graph_checks,c11_abi_checks,fatbin_checks}`:
  1. Cross-rung / cross-variant `extern "C" __global__` ABI drift (`tree-sitter-cuda` AST + `abi_sha256`).
  2. Illegal ISA or resource inheritance (`IMMA.S4`/`BMMA` on Hopper/Blackwell, `>100 KiB` / `>48w` on `sm_86/89/120a`).
  3. Duplicate regime variants or tampered `config_sha256` / `table_sha256`.
  4. Forbidden `#if __CUDA_ARCH__`, absolute skill-path leaks, or repo-brand portability leaks.
  5. `--fast-verify` / `ptxas`-only bypasses under `--strict`, missing `audit`/`faial` proofs, or non-zero stack/spills.
  6. Missing exported ELF kernel symbols in compiled `.fatbin` / `.cubin` artifacts (`--check-fatbins`).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .codegen_bundle_gate_parts.c11_abi_checks import (
    _PTR_ALIGN_MAP,
    _SCALAR_KIND_MAP,
    _check_abi_layout_seal,
    _check_c11_param_bindings,
    _check_mixed_bpw_dispatch,
    _eval_pp_expr,
    _filter_active_pp_lines,
    _iter_global_functions,
    compute_abi_sha256,
    extract_global_c_abi,
)
from .codegen_bundle_gate_parts.fatbin_checks import (
    _check_rung_fatbins,
    _extract_elf_exported_symbols,
)
from .codegen_bundle_gate_parts.graph_checks import (
    _AUX_ORPHAN_ROLES_EXEMPT,
    _EDGE_PTR_FAMILIES,
    _check_bundle_edge_contracts,
    _check_edge_compat_and_align,
    _check_kv_and_hadamard_contracts,
    _check_profile_requirements,
    _check_readonly_rung_input_const,
    _edge_ptr_align,
    _edge_ptr_base,
    _edge_ptr_family,
    _is_disconnected_exempt_role,
    _is_orphan_exempt_role,
    _is_scale_param,
    _role_param_map,
)
from .codegen_bundle_gate_parts.requant_checks import (
    _check_requant_profile_contracts,
    validate_requant_edge_spec,
)
from .codegen_regime_basis import (
    BUNDLE_ABI_VERSION,
    BUNDLE_SCHEMA_VERSION,
    RUNG_CAPABILITY_DAG,
    can_rung_inherit_variant,
    compute_config_sha256,
    compute_table_sha256,
    isa_features_to_mask,
)
from .codegen_tool_parts.verify import _expected_sass_methods
from .cuda_ast import mask_cpp
from .hygiene_tool import cuda_arch_ifdef_exempt_lines
from .kb_search import _PORTABILITY_FORBIDDEN_RE as _BRAND_LEAK_RE

SKILL_DIR = Path(__file__).resolve().parents[2]
_CUDA_ARCH_GUARD_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*__CUDA_ARCH__", re.MULTILINE)
_UNEXPANDED_TMPL_RE = re.compile(r"@@[A-Z0-9_]+@@")
_ALLOWED_FAIAL_SKIPS = frozenset({"SKIP_ARCH_PTX"})

__all__ = [
    "_AUX_ORPHAN_ROLES_EXEMPT",
    "_EDGE_PTR_FAMILIES",
    "_PTR_ALIGN_MAP",
    "_SCALAR_KIND_MAP",
    "_check_bundle_edge_contracts",
    "_check_c11_param_bindings",
    "_check_edge_compat_and_align",
    "_check_readonly_rung_input_const",
    "_edge_ptr_align",
    "_edge_ptr_base",
    "_edge_ptr_family",
    "_eval_pp_expr",
    "_extract_elf_exported_symbols",
    "_filter_active_pp_lines",
    "_is_disconnected_exempt_role",
    "_is_orphan_exempt_role",
    "_is_scale_param",
    "_iter_global_functions",
    "_role_param_map",
    "compute_abi_sha256",
    "extract_global_c_abi",
    "validate_requant_edge_spec",
    "verify_bundle",
]


def _empty_result(
    bdir: Path,
    *,
    strict: bool,
    check_fatbins: bool,
    failures: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    return {
        "kind": "bundle_verify",
        "schema_version": None,
        "bundle_dir": str(bdir),
        "strict": strict,
        "check_fatbins": check_fatbins,
        "emitted_rungs": [],
        "checked_variants": 0,
        "checked_abi": 0,
        "checked_fatbins": 0,
        "passed": False,
        "failure_count": len(failures),
        "failures": failures,
        "warnings": warnings,
    }


def _check_bundle_sha_seal(
    bdir: Path,
    manifest: dict[str, Any],
    *,
    strict: bool,
    fail_fn: Any,
) -> None:
    """Validate required common headers and SHA-256 seals recorded in `bundle_manifest.json`."""
    for req_rel in ("CMakeLists.txt", "common/primitives.cuh", "common/dispatch.hpp", "common/cg_ring_abi.h"):
        if not (bdir / req_rel).is_file():
            fail_fn("BUNDLE_MISSING_FILE", f"Required bundle file missing: `{req_rel}`.")

    common_meta = manifest.get("common") or {}
    ring_h_p = bdir / "common" / "cg_ring_abi.h"
    exp_ring_sha = str(common_meta.get("ring_abi_sha256") or "")
    if strict and not exp_ring_sha:
        fail_fn("BUNDLE_MISSING_RING_ABI_SHA", "Manifest `common.ring_abi_sha256` is required under `--strict`.")
    if ring_h_p.is_file() and exp_ring_sha:
        act_ring_sha = hashlib.sha256(ring_h_p.read_bytes()).hexdigest()
        if act_ring_sha != exp_ring_sha:
            fail_fn(
                "BUNDLE_RING_ABI_HASH_MISMATCH",
                f"`common/cg_ring_abi.h` SHA-256 `{act_ring_sha[:12]}` != manifest `ring_abi_sha256` `{exp_ring_sha[:12]}`.",
            )

    exp_api_sha = str(common_meta.get("bundle_api_sha256") or "")
    api_h_p = bdir / "common" / "cg_bundle_api.h"
    launcher_p = bdir / "common" / "cg_launcher.cu"
    if strict and not exp_api_sha:
        fail_fn("BUNDLE_MISSING_BUNDLE_API_SHA", "Manifest `common.bundle_api_sha256` is required under `--strict`.")
    if exp_api_sha or strict:
        if not api_h_p.is_file():
            fail_fn("BUNDLE_MISSING_FILE", "Required bundle file missing: `common/cg_bundle_api.h`.")
        elif exp_api_sha:
            act_api_sha = hashlib.sha256(api_h_p.read_bytes()).hexdigest()
            if act_api_sha != exp_api_sha:
                fail_fn(
                    "BUNDLE_API_HASH_MISMATCH",
                    f"`common/cg_bundle_api.h` SHA-256 `{act_api_sha[:12]}` != manifest `bundle_api_sha256` `{exp_api_sha[:12]}`.",
                )
        if not launcher_p.is_file():
            fail_fn("BUNDLE_MISSING_FILE", "Required bundle file missing: `common/cg_launcher.cu`.")


def _check_regime_diversity(
    r: str,
    role: str,
    role_meta: dict[str, Any],
    role_tables: dict[str, Any],
    roles_spec: dict[str, Any],
    variants: list[dict[str, Any]],
    fail_fn: Any,
) -> None:
    """Enforce orthogonal multi-variant emission under `--variants regime`."""
    role_op = str(role_meta.get("op") or "")
    is_modern_rung = not r.startswith(("r0_", "r0b_", "r1_"))
    needs_multi = (
        role_op in ("imma", "moe_gemm")
        or role in ("proj_fp4_tcgen05", "proj_fp4_omma", "l2_gate_up_act", "l2_down_resadd_norm", "norm_qk_rope_q")
        or str(role_meta.get("mode") or "") in ("omma_sf_nvfp4", "omma_sf_mxfp4")
        or (r == "r3_hopper" and role in ("proj_s8", "rung_isa_wgmma_fp8_ws"))
        or ((role_op in ("imma_s4", "attn_prefill", "attn_verify") or role == "attn_prefill") and is_modern_rung)
    )
    if needs_multi and len(variants) < 2:
        fail_fn(
            "BUNDLE_REGIME_SINGLETON",
            f"`{r}/{role}` (`{role_op}`) under `--variants regime` collapsed to {len(variants)} variant "
            "(must emit >= 2 orthogonal regime/occupancy variants for autotune).",
        )
    if len(variants) >= 2 and role_op in ("imma", "imma_s4", "moe_gemm"):
        reg_set = {str(v.get("regime") or "") for v in variants}
        tile_set = {
            (
                int((v.get("tile") or {}).get("bm") or 0),
                int((v.get("tile") or {}).get("bn") or 0),
                int((v.get("tile") or {}).get("split_k") or 1),
            )
            for v in variants
        }
        launch_set = {
            (
                int((v.get("launch") or {}).get("threads_per_cta") or 0),
                int((v.get("launch") or {}).get("max_regs") or 0),
            )
            for v in variants
        }
        if role_op in ("imma", "imma_s4") and len(reg_set) < 2 and len(tile_set) < 2:
            fail_fn(
                "BUNDLE_REGIME_NO_DIVERSITY",
                f"`{r}/{role}` under `--variants regime` emitted {len(variants)} variants with identical regime "
                f"{sorted(reg_set)} and identical tile geometry {sorted(tile_set)}.",
            )
        elif role_op == "moe_gemm" and len(reg_set) < 2 and len(tile_set) < 2 and len(launch_set) < 2:
            fail_fn(
                "BUNDLE_REGIME_NO_DIVERSITY",
                f"`{r}/{role}` under `--variants regime` emitted {len(variants)} identical MoE variants.",
            )
    if (
        is_modern_rung
        and role_op in ("imma", "imma_s4")
        and role in ("proj", "proj_s4")
        and variants
        and all(int((v.get("tile") or {}).get("split_k") or 1) > 1 for v in variants)
    ):
        role_mode_q = str(role_meta.get("mode") or "")
        has_sk1_sibling = False
        for sib_role, sib_tab in role_tables.items():
            if sib_role == role or not isinstance(sib_tab, dict):
                continue
            sib_meta = roles_spec.get(sib_role) if isinstance(roles_spec, dict) else None
            if (
                isinstance(sib_meta, dict)
                and str(sib_meta.get("op") or "") == role_op
                and str(sib_meta.get("mode") or "") == role_mode_q
                and any(
                    int((sv.get("tile") or {}).get("split_k") or 1) == 1
                    for sv in (sib_tab.get("variants") or [])
                    if isinstance(sv, dict)
                )
            ):
                has_sk1_sibling = True
                break
        if not has_sk1_sibling:
            fail_fn(
                "BUNDLE_REGIME_SPLITK_ONLY",
                f"`{r}/{role}` (`{role_op}/{role_mode_q}`) under `--variants regime` pinned ALL "
                f"{len(variants)} variants to `split_k > 1` with no `split_k == 1` prefill variant/role.",
            )


def _check_variant_strict_proofs(
    r: str,
    role: str,
    sym: str,
    v: dict[str, Any],
    rm: dict[str, Any],
    role_meta: dict[str, Any] | None,
    fail_fn: Any,
) -> None:
    """Validate strict per-variant `ptxas`, stack/spills, `audit`, `sass-verify`, and `faial` proofs."""
    ver = v.get("verification")
    if not isinstance(ver, dict):
        fail_fn("BUNDLE_MISSING_VERIFICATION", f"`{r}/{role}/{sym}` missing `verification` record.")
        return
    if not ver.get("ptxas_ok"):
        fail_fn("BUNDLE_PTXAS_NOT_OK", f"`{r}/{role}/{sym}` ptxas_ok != true.")
    if int(ver.get("stack_bytes") or 0) != 0 or int(ver.get("spills") or 0) != 0:
        fail_fn("BUNDLE_SPILL_OR_STACK", f"`{r}/{role}/{sym}` stack={ver.get('stack_bytes')} spills={ver.get('spills')}.")
    if ver.get("audit_ok") is not True:
        fail_fn("BUNDLE_AUDIT_NOT_OK", f"`{r}/{role}/{sym}` audit_ok != true under `--strict`.")
    if ver.get("sass_verify_ok") is False:
        fail_fn("BUNDLE_SASS_VERIFY_FAILED", f"`{r}/{role}/{sym}` sass_verify_ok == false under `--strict`.")
    elif isinstance(role_meta, dict):
        exp_sass = _expected_sass_methods({
            "op": role_meta.get("op"),
            "quant": role_meta.get("mode"),
            "sm": v.get("anchor_sm") or rm.get("anchor_sm") or "sm_89",
        })
        if exp_sass and ver.get("sass_verify_ok") is not True:
            fail_fn(
                "BUNDLE_SASS_VERIFY_MISSING",
                f"`{r}/{role}/{sym}` requires `sass-verify` ({', '.join(exp_sass)}) "
                f"but `sass_verify_ok={ver.get('sass_verify_ok')}` under `--strict`.",
            )
    fai_ok = ver.get("faial_ok")
    fai_skip = str(ver.get("faial_skip_reason") or "")
    if fai_ok is not True and fai_skip not in _ALLOWED_FAIAL_SKIPS:
        fail_fn(
            "BUNDLE_FAIAL_NOT_OK",
            f"`{r}/{role}/{sym}` faial_ok={fai_ok} without allowlisted skip reason (`{fai_skip}`).",
        )


def _scan_bundle_portability(bdir: Path, fail_fn: Any) -> None:
    """Reject absolute skill-path leaks, project-brand leaks, and forbidden `#if __CUDA_ARCH__` guards."""
    skill_str = str(SKILL_DIR)
    for fp in sorted(bdir.rglob("*")):
        if not fp.is_file() or (fp.suffix not in (".cu", ".cuh", ".h", ".hpp", ".cmake") and fp.name != "CMakeLists.txt"):
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        rel = fp.relative_to(bdir)
        if skill_str in txt:
            fail_fn("BUNDLE_SKILL_PATH_LEAK", f"`{rel}` leaks absolute skill path `{skill_str}`.")
        m_brand = _BRAND_LEAK_RE.search(txt)
        if m_brand:
            fail_fn("BUNDLE_BRAND_LEAK", f"`{rel}` contains non-portable project token `{m_brand.group(0)}`.")
        if _CUDA_ARCH_GUARD_RE.search(txt):
            masked_lines = mask_cpp(txt, mask_strings=False).splitlines()
            exempt = cuda_arch_ifdef_exempt_lines(masked_lines)
            for lno, ln in enumerate(masked_lines, 1):
                if _CUDA_ARCH_GUARD_RE.search(ln) and lno not in exempt:
                    fail_fn("BUNDLE_CUDA_ARCH_GUARD", f"`{rel}:{lno}` contains forbidden `#if __CUDA_ARCH__` guard.")


def verify_bundle(
    bundle_dir: Path,
    *,
    strict: bool = True,
    check_fatbins: bool = False,
    target_rung: str | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Run all non-bypassable contract gates on a generated multi-rung bundle directory."""
    bdir = Path(bundle_dir).resolve()
    failures: list[str] = []
    warnings: list[str] = []

    def _fail(code: str, msg: str) -> None:
        failures.append(f"{code}: {msg}")

    man_path = bdir / "bundle_manifest.json"
    if not man_path.is_file():
        _fail("BUNDLE_MISSING_MANIFEST", f"Missing `{man_path}`.")
        return _empty_result(bdir, strict=strict, check_fatbins=check_fatbins, failures=failures, warnings=warnings)

    try:
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _fail("BUNDLE_BAD_MANIFEST_JSON", f"Failed to parse `{man_path}`: {exc}")
        return _empty_result(bdir, strict=strict, check_fatbins=check_fatbins, failures=failures, warnings=warnings)

    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        _fail("BUNDLE_SCHEMA_VERSION", f"Expected `schema_version == '{BUNDLE_SCHEMA_VERSION}'`, got `{manifest.get('schema_version')}`.")
    if manifest.get("abi_version") != BUNDLE_ABI_VERSION:
        _fail("BUNDLE_ABI_VERSION", f"Expected `abi_version == {BUNDLE_ABI_VERSION}`, got `{manifest.get('abi_version')}`.")

    _check_bundle_sha_seal(bdir, manifest, strict=strict, fail_fn=_fail)
    if strict:
        if not manifest.get("verified"):
            _fail("BUNDLE_UNVERIFIED", "Manifest has `verified=false`; `--strict` forbids unverified bundles.")
        if manifest.get("fast_verify_only"):
            _fail("BUNDLE_FAST_VERIFY_BYPASS", "Manifest was emitted with `fast_verify_only=true` (`ptxas`-only); `--strict` requires full gates.")
        if not manifest.get("passed"):
            _fail("BUNDLE_MANIFEST_FAILED", "Manifest itself reports `passed=false`.")

    emitted_rungs = list(manifest.get("emitted_rungs") or [])
    if not emitted_rungs:
        _fail("BUNDLE_NO_RUNGS", "Manifest contains zero `emitted_rungs`.")
    fatbin_rungs = set(emitted_rungs)
    if target_rung is not None:
        tr_norm = str(target_rung).strip().lower()
        if tr_norm not in emitted_rungs:
            _fail("BUNDLE_UNKNOWN_TARGET_RUNG", f"`--rung {target_rung}` is not in `emitted_rungs` ({', '.join(emitted_rungs)}).")
            fatbin_rungs = set()
        else:
            fatbin_rungs = {tr_norm}

    roles_spec = manifest.get("roles_spec") or {}
    if not isinstance(roles_spec, dict) or not roles_spec:
        _fail("BUNDLE_MISSING_ROLES_SPEC", "Manifest missing non-empty `roles_spec` ABI contract table.")
    else:
        _check_kv_and_hadamard_contracts(roles_spec, _fail, warnings)
        eff_profile = str(profile or manifest.get("profile") or "").strip().lower() or None
        _check_bundle_edge_contracts(manifest, roles_spec, strict=strict, eff_profile=eff_profile, fail_fn=_fail)
        _check_readonly_rung_input_const(roles_spec, fail_fn=_fail)
        _check_c11_param_bindings(bdir, roles_spec, fail_fn=_fail)

    for tmpl_rel in ("common/cg_pipeline_exec.c", "common/cg_pipeline_api.h"):
        tmpl_p = bdir / tmpl_rel
        if not tmpl_p.is_file():
            continue
        leaks = sorted(set(_UNEXPANDED_TMPL_RE.findall(tmpl_p.read_text(encoding="utf-8", errors="replace"))))
        if leaks:
            if tmpl_rel == "common/cg_pipeline_exec.c":
                _fail("BUNDLE_UNEXPANDED_TEMPLATE", f"`{tmpl_rel}` contains unexpanded template token(s): {', '.join(leaks[:8])}.")
            _fail("BUNDLE_PIPELINE_EXEC_TEMPLATE_LEAK", f"`{tmpl_rel}` contains unexpanded template token(s): {', '.join(leaks[:8])}.")

    if profile is not None:
        _check_profile_requirements(bdir, manifest, roles_spec, emitted_rungs, profile, _fail)

    _check_abi_layout_seal(bdir, manifest, _fail)
    _check_mixed_bpw_dispatch(bdir, manifest, roles_spec, _fail)
    _check_requant_profile_contracts(bdir, manifest, _fail)

    _scan_bundle_portability(bdir, _fail)

    rungs_data = manifest.get("rungs") or {}
    emitted_roles: set[str] = set()
    checked_variants = 0
    checked_abi = 0
    checked_fatbins = 0
    src_cache: dict[Path, str] = {}
    is_regime_mode = str(manifest.get("variants_mode") or "1").strip().lower() == "regime"

    for r in emitted_rungs:
        rm = rungs_data.get(r)
        if not isinstance(rm, dict):
            _fail("BUNDLE_MISSING_RUNG_META", f"Rung `{r}` listed in `emitted_rungs` has no entry in `rungs`.")
            continue
        if r not in RUNG_CAPABILITY_DAG:
            _fail("BUNDLE_UNKNOWN_RUNG", f"Unknown rung `{r}` in `emitted_rungs`.")
            continue
        for r_req in (f"rungs/{r}/primitives.cuh", f"rungs/{r}/overrides.cuh", f"rungs/{r}/rung.cmake"):
            if not (bdir / r_req).is_file():
                _fail("BUNDLE_MISSING_RUNG_FILE", f"Missing `{r_req}`.")

        role_tables = rm.get("role_tables") or {}
        emitted_roles.update(role_tables.keys())
        for role, rtab in role_tables.items():
            variants = list(rtab.get("variants") or [])
            if not variants:
                _fail("BUNDLE_EMPTY_VARIANTS", f"`{r}/{role}` has empty `variants` list.")
                continue
            exp_tsha = compute_table_sha256(variants)
            got_tsha = str(rtab.get("table_sha256") or "")
            if got_tsha != exp_tsha:
                _fail("BUNDLE_TABLE_HASH_MISMATCH", f"`{r}/{role}` table_sha256 `{got_tsha}` != computed `{exp_tsha}`.")

            seen_cfg: set[str] = set()
            seen_syms: set[str] = set()
            seen_no_gm: set[tuple[Any, ...]] = set()
            role_meta = roles_spec.get(role) if isinstance(roles_spec, dict) else None
            expected_abi_sha = str(role_meta.get("abi_sha256") or "") if isinstance(role_meta, dict) else ""
            if isinstance(role_meta, dict):
                spec_params = role_meta.get("c_abi_params")
                if not isinstance(spec_params, list):
                    _fail("BUNDLE_MISSING_ROLE_ABI_PARAMS", f"`roles_spec.{role}` missing `c_abi_params` list.")
                elif expected_abi_sha and compute_abi_sha256(spec_params) != expected_abi_sha:
                    _fail("BUNDLE_ROLE_ABI_HASH_MISMATCH", f"`roles_spec.{role}` c_abi_params hash != abi_sha256 `{expected_abi_sha[:12]}`.")

            if is_regime_mode and isinstance(role_meta, dict):
                _check_regime_diversity(r, role, role_meta, role_tables, roles_spec, variants, _fail)

            for v in variants:
                checked_variants += 1
                sym = str(v.get("symbol") or "")
                if not sym:
                    _fail("BUNDLE_EMPTY_SYMBOL", f"`{r}/{role}` has variant with empty `symbol`.")
                    continue
                if sym in seen_syms:
                    _fail("BUNDLE_DUPLICATE_SYMBOL", f"`{r}/{role}` duplicates symbol `{sym}`.")
                seen_syms.add(sym)

                csha = compute_config_sha256(v)
                if str(v.get("config_sha256") or "") != csha:
                    _fail("BUNDLE_CONFIG_HASH_MISMATCH", f"`{r}/{role}/{sym}` config_sha256 mismatch.")
                if csha in seen_cfg:
                    _fail("BUNDLE_DUPLICATE_VARIANT", f"`{r}/{role}` contains duplicate variant config `{csha[:12]}`.")
                seen_cfg.add(csha)
                if is_regime_mode and len(variants) >= 2:
                    vt = v.get("tile") or {}
                    vl = v.get("launch") or {}
                    no_gm_key = (
                        int(vt.get("bm") or 0), int(vt.get("bn") or 0), int(vt.get("bk") or 0),
                        int(vt.get("stages") or 1), int(vt.get("split_k") or 1),
                        int(vl.get("threads_per_cta") or 0), int(vl.get("min_blocks_per_sm") or 0),
                        int(vl.get("max_regs") or 0), str(v.get("isa_backend") or ""),
                    )
                    if no_gm_key in seen_no_gm:
                        _fail("BUNDLE_GROUP_M_CLONE_VARIANT", f"`{r}/{role}/{sym}` duplicates another regime variant differing only by `group_m`.")
                    seen_no_gm.add(no_gm_key)

                req_feats = list(v.get("required_isa_features") or [])
                try:
                    calc_mask = isa_features_to_mask(req_feats)
                    if v.get("required_isa_mask") is not None and int(v["required_isa_mask"]) != calc_mask:
                        _fail("BUNDLE_ISA_MASK_MISMATCH", f"`{r}/{role}/{sym}` required_isa_mask mismatch.")
                except ValueError as exc:
                    _fail("BUNDLE_UNKNOWN_ISA_FEATURE", f"`{r}/{role}/{sym}`: {exc}")

                cap_ok, cap_reason = can_rung_inherit_variant(r, v)
                if not cap_ok:
                    _fail("BUNDLE_ILLEGAL_RUNG_CAP", f"`{r}/{role}/{sym}`: {cap_reason}")

                cu_rel = str(v.get("path") or "")
                cu_path = bdir / cu_rel if cu_rel else None
                if cu_path is None or not cu_path.is_file():
                    _fail("BUNDLE_MISSING_VARIANT_CU", f"`{r}/{role}/{sym}` missing source `{cu_rel}`.")
                else:
                    if cu_path not in src_cache:
                        src_cache[cu_path] = cu_path.read_text(encoding="utf-8")
                    ast_params = extract_global_c_abi(src_cache[cu_path], sym)
                    if ast_params is None:
                        _fail("BUNDLE_MISSING_GLOBAL_SYMBOL", f"`{r}/{role}` symbol `{sym}` not found as `__global__` in `{cu_rel}`.")
                    else:
                        checked_abi += 1
                        bad_struct = [p for p in ast_params if str(p["kind"]).startswith("struct:")]
                        if bad_struct:
                            _fail("BUNDLE_NON_FLAT_C_ABI", f"`{r}/{role}/{sym}` passes non-POD struct by value in extern C kernel: {[p['c_type'] for p in bad_struct]}.")
                        real_abi_sha = compute_abi_sha256(ast_params)
                        v_abi_sha = str(v.get("abi_sha256") or "")
                        if v_abi_sha != real_abi_sha:
                            _fail("BUNDLE_ABI_MANIFEST_DRIFT", f"`{r}/{role}/{sym}` manifest abi_sha256 `{v_abi_sha[:12]}` != AST `{real_abi_sha[:12]}`.")
                        if expected_abi_sha and real_abi_sha != expected_abi_sha:
                            _fail("BUNDLE_ABI_MISMATCH", f"`{r}/{role}/{sym}` AST abi_sha256 `{real_abi_sha[:12]}` != role contract `{expected_abi_sha[:12]}`.")

                if strict:
                    _check_variant_strict_proofs(r, role, sym, v, rm, role_meta, _fail)

        if check_fatbins and r in fatbin_rungs:
            checked_fatbins += _check_rung_fatbins(bdir, r, role_tables, _fail)

    if (strict or profile is not None) and isinstance(roles_spec, dict):
        for rname in sorted(roles_spec):
            if rname not in emitted_roles:
                _fail(
                    "BUNDLE_PHANTOM_ROLE_SPEC",
                    f"Role `{rname}` in `roles_spec` has zero emitted variants in any rung's `role_tables` "
                    "(synthetic manifest injection is forbidden under `--strict` or `--profile`).",
                )

    return {
        "kind": "bundle_verify",
        "bundle_dir": str(bdir),
        "schema_version": manifest.get("schema_version"),
        "strict": strict,
        "check_fatbins": check_fatbins,
        "target_rung": target_rung,
        "profile": profile,
        "emitted_rungs": emitted_rungs,
        "checked_variants": checked_variants,
        "checked_abi": checked_abi,
        "checked_fatbins": checked_fatbins,
        "passed": len(failures) == 0,
        "failure_count": len(failures),
        "failures": failures,
        "warnings": warnings,
    }

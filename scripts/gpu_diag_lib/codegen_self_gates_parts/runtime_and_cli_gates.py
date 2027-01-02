"""Codegen runtime contract helper, bundle routing, CLI flag forwarding, and live perf-gate checks."""
from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from typing import Any

from .common import (
    _REQUIRED_ISA_TAG_PROBES,
    _REQUIRED_MULTIRUNG_CLI_FLAGS,
    _REQUIRED_RUNTIME_CONTRACT_HELPERS,
)


def _scan_runtime_and_cli_gates(skill_dir: Path, lib_dir: Path, diag_py: Path, is_live_skill: bool) -> list[str]:
    errs: list[str] = []
    # 1. Dead contract helpers (must have >= 1 runtime call outside defining module)
    runtime_py: list[Path] = []
    if lib_dir.is_dir():
        runtime_py.extend(sorted(p for p in lib_dir.rglob("*.py") if "__pycache__" not in p.parts))
    if diag_py.is_file():
        runtime_py.append(diag_py)

    called_by_file: dict[Path, set[str]] = {}
    for py_p in runtime_py:
        try:
            tree = ast.parse(py_p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name):
                    names.add(fn.id)
                elif isinstance(fn, ast.Attribute):
                    names.add(fn.attr)
        called_by_file[py_p] = names

    for def_file, sym in _REQUIRED_RUNTIME_CONTRACT_HELPERS:
        def_path = lib_dir / def_file
        if not def_path.is_file():
            continue
        def_src = def_path.read_text(encoding="utf-8", errors="replace")
        if f"def {sym}(" not in def_src:
            continue
        callers = [p for p, calls in called_by_file.items() if p != def_path and sym in calls]
        if not callers:
            errs.append(
                f"DEAD_CONTRACT_HELPER: `{sym}` in `scripts/gpu_diag_lib/{def_file}` has 0 runtime callers "
                "in `scripts/gpu_diag_lib/` or `scripts/gpu_diag.py` (wire into active pipeline)."
            )

    # 2. Stale Faial skip bypass in verify.py
    ver_py = lib_dir / "codegen_tool_parts" / "verify.py"
    if ver_py.is_file():
        v_txt = ver_py.read_text(encoding="utf-8", errors="replace")
        m_sk = re.search(r'"SKIP_ATOM_FENCE"|\'SKIP_ATOM_FENCE\'', v_txt)
        if m_sk:
            lno = v_txt.count("\n", 0, m_sk.start()) + 1
            errs.append(
                f"STALE_FAIAL_SKIP: `scripts/gpu_diag_lib/codegen_tool_parts/verify.py:{lno}` still uses "
                "`SKIP_ATOM_FENCE` (remove obsolete Faial bypass)."
            )

    # 3. Bundle trait routing completeness in codegen_bundle.py
    cb_paths = [p for p in (lib_dir / "codegen_bundle.py", *sorted((lib_dir / "codegen_bundle_parts").glob("*.py"))) if p.is_file()]
    if cb_paths:
        cb_txt = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in cb_paths)
        if "def plan_fusion_bundle(" in cb_txt:
            if "mamba2_ssd_chunk_scan" not in cb_txt:
                errs.append(
                    "BUNDLE_TRAIT_ROUTING_GAP: `scripts/gpu_diag_lib/codegen_bundle.py` never routes `recur=ssm2` "
                    "to `gdn_ssm/mamba2_ssd_chunk_scan`."
                )
            if "swa_decode" not in cb_txt:
                errs.append(
                    "BUNDLE_TRAIT_ROUTING_GAP: `scripts/gpu_diag_lib/codegen_bundle.py` never routes `attn=swa` "
                    "to `attn_decode/swa_decode`."
                )
            if not re.search(r'traits\["norm"\]\s*==\s*"layernorm"', cb_txt):
                errs.append(
                    "BUNDLE_TRAIT_ROUTING_GAP: `scripts/gpu_diag_lib/codegen_bundle.py` never routes `norm=layernorm` "
                    "to `norm_quant/layernorm_quant`."
                )
            if re.search(
                r'"role"\s*:\s*"attn_verify"\s*,\s*"op"\s*:\s*"attn_verify"\s*,\s*"quant"\s*:\s*"k5v5_verify"\s*,\s*"sm"\s*:\s*sm_norm\s*\}',
                cb_txt,
            ):
                errs.append(
                    "BUNDLE_TRAIT_ROUTING_GAP: `scripts/gpu_diag_lib/codegen_bundle.py` emits bare planar `k5v5_verify` "
                    "alongside `paged_4k` `attn_decode` (align `attn_verify` `kv_pack` with `attn_decode`)."
                )

    # 4. ISA feature tagging accuracy in codegen_regime_basis.py
    crb_path = lib_dir / "codegen_regime_basis.py"
    if crb_path.is_file():
        crb_txt = crb_path.read_text(encoding="utf-8", errors="replace")
        if "def infer_required_isa_features(" in crb_txt:
            try:
                if skill_dir.resolve() == Path(__file__).resolve().parents[3]:
                    from .. import codegen_regime_basis as mod
                else:
                    spec = importlib.util.spec_from_file_location("_gd_crb_lint", crb_path)
                    if not (spec and spec.loader):
                        mod = None
                    else:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                infer_fn = getattr(mod, "infer_required_isa_features", None) if mod is not None else None
                if callable(infer_fn):
                    for op_v, q_v, sm_v, eng_v, req_feat in _REQUIRED_ISA_TAG_PROBES:
                        got = set(infer_fn(op=op_v, quant=q_v, sm_num=sm_v, engine=eng_v))
                        if req_feat not in got:
                            errs.append(
                                f"ISA_FEATURE_TAG_GAP: `infer_required_isa_features({op_v}/{q_v}@sm_{sm_v})` "
                                f"returned {sorted(got)} without required `{req_feat}`."
                            )
            except Exception as exc:
                errs.append(f"ISA_FEATURE_TAG_GAP: failed to load `codegen_regime_basis.py`: {exc}")

    # 5. Multi-rung CLI flag forwarding (never silently drop single-kernel flags under --rungs --emit-bundle)
    cg_cmd_candidates = [p for p in (diag_py, lib_dir / "cli_handlers" / "codegen_cmds.py") if p.is_file()]
    for cg_cmd_p in cg_cmd_candidates:
        d_txt = cg_cmd_p.read_text(encoding="utf-8", errors="replace")
        if "emit_multirung_bundle(" not in d_txt:
            continue
        try:
            dtree = ast.parse(d_txt)
        except SyntaxError:
            dtree = None
        if dtree is not None:
            for node in ast.walk(dtree):
                if isinstance(node, ast.FunctionDef) and node.name == "_cmd_codegen":
                    for sub in ast.walk(node):
                        if not isinstance(sub, ast.If):
                            continue
                        cond_src = ast.unparse(sub.test) if hasattr(ast, "unparse") else ""
                        if "args.rungs" not in cond_src or "is not None" not in cond_src:
                            continue
                        body_has_mr = any(
                            isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Name)
                            and n.func.id == "emit_multirung_bundle"
                            for n in ast.walk(sub)
                        )
                        if not body_has_mr:
                            continue
                        used_attrs = {
                            n.attr
                            for n in ast.walk(sub)
                            if isinstance(n, ast.Attribute)
                            and isinstance(n.value, ast.Name)
                            and n.value.id == "args"
                        }
                        dropped = [f for f in _REQUIRED_MULTIRUNG_CLI_FLAGS if f not in used_attrs]
                        if dropped:
                            errs.append(
                                f"MULTIRUNG_CLI_DROPPED_FLAG: `{cg_cmd_p.relative_to(skill_dir).as_posix()}` `_cmd_codegen` silently drops "
                                f"{len(dropped)} CLI flag(s) under `--rungs --emit-bundle`: {', '.join(dropped)} "
                                "(forward to `emit_multirung_bundle` or reject fail-closed)."
                            )
                        break
                    break

    # 6. TU116 Tensor Core hardcode check in codegen_bundle_api.py
    api_path = lib_dir / "codegen_bundle_api.py"
    if api_path.is_file():
        api_txt = api_path.read_text(encoding="utf-8", errors="replace")
        m_tc = re.search(r"\*out_has_tc\s*=\s*\(sm_num\s*>=\s*70\)\s*\?\s*1\s*:\s*0\s*;", api_txt)
        if m_tc:
            lno = api_txt.count("\n", 0, m_tc.start()) + 1
            errs.append(
                f"HARDCODED_TU116_TC: `scripts/gpu_diag_lib/codegen_bundle_api.py:{lno}` blindly assumes "
                "`sm_num >= 70` has Tensor Cores (probe live TC support for TU116 `sm_75` guard)."
            )

    # 12. Regime basis collapse guard (only run when inspecting the live skill directory itself)
    is_live_skill = skill_dir.resolve() == Path(__file__).resolve().parents[3]
    if (
        is_live_skill
        and (lib_dir / "codegen_policy.py").is_file()
        and (lib_dir / "codegen_bundle.py").is_file()
        and (lib_dir / "codegen_regime_basis.py").is_file()
    ):
        try:
            from ..codegen_bundle import plan_fusion_bundle as _plan_fb
            from ..codegen_policy import synthesize_policies as _synth_pol
            from ..codegen_regime_basis import select_regime_candidates as _sel_reg

            regime_probes: list[tuple[str, str, dict[str, Any], int]] = [
                ("imma_s4/w4a4_keeper+silu_i8out", "sm_89", {"op": "imma_s4", "quant": "w4a4_keeper", "out_epilogue": "silu_i8out"}, 2),
                ("imma/dp4a_tiled_gemm@sm_61", "sm_61", {"op": "imma", "quant": "dp4a_tiled_gemm"}, 2),
                ("attn_prefill/flash_i8", "sm_89", {"op": "attn_prefill", "quant": "flash_i8"}, 2),
                ("attn_prefill/dp4a_flash_prefill@sm_61", "sm_61", {"op": "attn_prefill", "quant": "dp4a_flash_prefill"}, 2),
                ("attn_prefill/mla_i8", "sm_89", {"op": "attn_prefill", "quant": "mla_i8"}, 2),
                ("attn_prefill/flash_bidir_varlen", "sm_89", {"op": "attn_prefill", "quant": "flash_bidir_varlen"}, 2),
                ("attn_verify/k5v5_paged_verify", "sm_89", {"op": "attn_verify", "quant": "k5v5_paged_verify"}, 2),
                ("attn_verify/k5v5_imma_verify", "sm_89", {"op": "attn_verify", "quant": "k5v5_imma_verify"}, 2),
                ("attn_verify/mla_decode", "sm_89", {"op": "attn_verify", "quant": "mla_decode"}, 2),
                ("moe_gemm/resident_grouped", "sm_89", {"op": "moe_gemm", "quant": "resident_grouped"}, 2),
                ("moe_gemm/resident_grouped@sm_61", "sm_61", {"op": "moe_gemm", "quant": "resident_grouped"}, 2),
                ("moe_gemm/moe_vram_ring_stream", "sm_89", {"op": "moe_gemm", "quant": "moe_vram_ring_stream"}, 2),
                ("gdn_ssm/wy_chunk", "sm_89", {"op": "gdn_ssm", "quant": "wy_chunk"}, 2),
                ("norm_quant/k5v5_kv+qknorm_rope_kvstore", "sm_89", {"op": "norm_quant", "quant": "k5v5_kv", "epilogue": "qknorm_rope_kvstore"}, 2),
                ("train_bwd/ozaki2_crt_gemm", "sm_89", {"op": "train_bwd", "quant": "ozaki2_crt_gemm"}, 2),
                ("train_bwd/ozaki3_gemm", "sm_89", {"op": "train_bwd", "quant": "ozaki3_gemm"}, 2),
                ("train_bwd/flash_attn_bwd", "sm_89", {"op": "train_bwd", "quant": "flash_attn_bwd"}, 2),
                ("train_bwd/lora_fused_gemm", "sm_89", {"op": "train_bwd", "quant": "lora_fused_gemm"}, 2),
                ("train_bwd/fp8_bwd_2lvl", "sm_89", {"op": "train_bwd", "quant": "fp8_bwd_2lvl"}, 2),
                ("sample/sample_topkp_minp", "sm_89", {"op": "sample", "quant": "sample_topkp_minp"}, 2),
                ("sample/diffusion_unmask_step", "sm_89", {"op": "sample", "quant": "diffusion_unmask_step"}, 2),
                ("gdn_ssm/delta_decode", "sm_89", {"op": "gdn_ssm", "quant": "delta_decode"}, 2),
                ("gdn_ssm/kda_decode", "sm_89", {"op": "gdn_ssm", "quant": "kda_decode"}, 2),
                ("gdn_ssm/mamba2_ssd_chunk_scan", "sm_89", {"op": "gdn_ssm", "quant": "mamba2_ssd_chunk_scan"}, 2),
                ("attn_verify/dsa_indexer", "sm_89", {"op": "attn_verify", "quant": "dsa_indexer"}, 2),
                ("attn_decode/dsa_sparse_attn", "sm_89", {"op": "attn_decode", "quant": "dsa_sparse_attn"}, 2),
                ("norm_quant/gated_attn_sigmoid", "sm_89", {"op": "norm_quant", "epilogue": "gated_attn_sigmoid"}, 2),
                ("norm_quant/mhc_sinkhorn_mix", "sm_89", {"op": "norm_quant", "epilogue": "mhc_sinkhorn_mix"}, 2),
                ("norm_quant/attn_res_depth", "sm_89", {"op": "norm_quant", "epilogue": "attn_res_depth"}, 2),
                ("norm_quant/mtp_fuse_hidden_embed", "sm_89", {"op": "norm_quant", "epilogue": "mtp_fuse_hidden_embed"}, 2),
                ("embed/engram_lookup_gate", "sm_89", {"op": "embed", "quant": "engram_lookup_gate"}, 2),
                ("moe_route/topk_bias_zero_expert", "sm_89", {"op": "moe_route", "epilogue": "topk_bias_zero_expert"}, 2),
                ("rung_isa/transposed_imma_s8", "sm_89", {"op": "rung_isa", "quant": "transposed_imma_s8"}, 2),
                ("rung_isa/bmma_168256_and", "sm_89", {"op": "rung_isa", "quant": "bmma_168256_and"}, 2),
                ("vision/patch_embed_conv", "sm_89", {"op": "vision", "quant": "patch_embed_conv"}, 2),
                ("collective/allreduce_1shot_2shot", "sm_89", {"op": "collective", "quant": "allreduce_1shot_2shot"}, 2),
            ]
            for label, probe_sm, kw_p, min_v in regime_probes:
                pl_p = _synth_pol(sm=probe_sm, include_regime_basis=True, **kw_p)
                sel_p = _sel_reg(pl_p["candidates"], variants_mode="regime", max_variants=6)
                if len(sel_p) < min_v:
                    errs.append(
                        f"REGIME_BASIS_COLLAPSE: `{label}` on `{probe_sm}` under `include_regime_basis=True` collapsed to "
                        f"{len(sel_p)} variant(s) (< {min_v}); add orthogonal tile/occupancy/reg-cap regime candidates."
                    )

            for imma_q in ("int8", "nvfp4_k16", "mxfp8", "fp8_e4m3_b128", "q5_k", "q6_k", "q8_0p", "trellis_2b"):
                pl_q = _synth_pol(op="imma", quant=imma_q, sm="sm_89", include_regime_basis=True)
                sel_q = _sel_reg(pl_q["candidates"], variants_mode="regime", max_variants=6)
                tiles_q = {(c.get("bm"), c.get("bn")) for _, c in sel_q}
                regs_q = {reg for reg, _ in sel_q}
                if len(sel_q) < 3 or (len(tiles_q) < 2 and len(regs_q) < 2):
                    errs.append(
                        f"REGIME_BASIS_COLLAPSE: standalone `imma/{imma_q}` on `sm_89` under `include_regime_basis=True` "
                        f"emitted weak regime basis (variants={len(sel_q)}, regs={sorted(regs_q)}, tiles={sorted(tiles_q)}); "
                        "need >= 3 variants spanning >= 2 tile geometries or regimes."
                    )

            fb_dense = _plan_fb(sm="sm_89", profile="llm_dense")
            ks_dense = fb_dense.get("kernels") or []
            for role_chk in ("proj", "proj_s4"):
                rm = next((k for k in ks_dense if k.get("role") == role_chk), None)
                if rm is not None and str(rm.get("split_k") or "off") != "off":
                    has_sk1 = any(
                        k.get("role") != role_chk
                        and k.get("op") == rm.get("op")
                        and k.get("quant") == rm.get("quant")
                        and str(k.get("split_k") or "off") == "off"
                        for k in ks_dense
                    )
                    if not has_sk1:
                        errs.append(
                            f"REGIME_BASIS_COLLAPSE: `llm_dense` role `{role_chk}` (`{rm.get('op')}/{rm.get('quant')}`) "
                            "forces `split_k='auto'` with zero `split_k='off'` single-stage prefill role "
                            "(make primary role `split_k='off'` and emit a separate `*_splitk` companion role if needed)."
                        )

            # Verify all 8 engine profiles + sm_120a proj_s8_tiled + multi-GPU collective/trait wiring
            from ..codegen_codec_registry import BUNDLE_PROFILE_REQUIREMENTS as _PROF_REQ

            for prof_nm in sorted(_PROF_REQ):
                for chk_sm in ("sm_89", "sm_90a", "sm_100a", "sm_120a"):
                    fb_p = _plan_fb(sm=chk_sm, profile=prof_nm)
                    if not (fb_p.get("kernels") or []):
                        errs.append(f"PROFILE_WIRING_GAP: profile `{prof_nm}` @ `{chk_sm}` planned 0 kernels.")
            fb_120 = _plan_fb(sm="sm_120a", profile="llm_dense")
            ks_120 = fb_120.get("kernels") or []
            if not any(k.get("role") == "proj_s8_tiled" for k in ks_120):
                errs.append(
                    "PROFILE_WIRING_GAP: `llm_dense` @ `sm_120a` is missing `proj_s8_tiled` (`imma/int8`)."
                )
            if not any(k.get("role") == "proj_fp4_omma" and k.get("quant") == "omma_sf_nvfp4" for k in ks_120):
                errs.append(
                    "PROFILE_WIRING_GAP: `llm_dense` @ `sm_120a` is missing native 2x FP4 `proj_fp4_omma` (`omma_sf_nvfp4`)."
                )
            fb_120_mx = _plan_fb(sm="sm_120a", profile="llm_dense", model_traits="weight_quant=mxfp4")
            if not any(k.get("role") == "proj_fp4_omma" and k.get("quant") == "omma_sf_mxfp4" for k in (fb_120_mx.get("kernels") or [])):
                errs.append(
                    "PROFILE_WIRING_GAP: `llm_dense` (`weight_quant=mxfp4`) @ `sm_120a` is missing native `proj_fp4_omma` (`omma_sf_mxfp4`)."
                )
            fb_100 = _plan_fb(sm="sm_100a", profile="llm_dense")
            if not any(k.get("role") == "proj_fp4_tcgen05" and k.get("quant") == "tcgen05_utcomma_fp4" for k in (fb_100.get("kernels") or [])):
                errs.append(
                    "PROFILE_WIRING_GAP: `llm_dense` @ `sm_100a` is missing native 2x FP4 `proj_fp4_tcgen05` (`tcgen05_utcomma_fp4`)."
                )
            fb_coll = _plan_fb(sm="sm_89", profile="llm_dense", include_collective=True)
            if not any(k.get("op") == "collective" for k in (fb_coll.get("kernels") or [])):
                errs.append(
                    "PROFILE_WIRING_GAP: `plan_fusion_bundle(include_collective=True)` emitted 0 `collective` roles."
                )
            fb_ssm = _plan_fb(sm="sm_89", model_traits="recur=ssm2,attn=swa,norm=layernorm")
            ssm_modes = {(k.get("op"), k.get("quant") or k.get("epilogue")) for k in (fb_ssm.get("kernels") or [])}
            for req_pair in (
                ("gdn_ssm", "mamba2_ssd_chunk_scan"),
                ("attn_decode", "swa_decode"),
                ("norm_quant", "layernorm_quant"),
            ):
                if req_pair not in ssm_modes:
                    errs.append(f"BUNDLE_TRAIT_ROUTING_GAP: live trait plan missing `{req_pair[0]}/{req_pair[1]}`.")
        except Exception as exc:
            errs.append(f"REGIME_BASIS_COLLAPSE: failed live regime probe: {exc}")

    # 13. `--rungs all` must include Volta (`r0b_volta`, sm_70) and Ampere DC (`r2_ampere_dc`, sm_80)
    if is_live_skill and (lib_dir / "codegen_multirung.py").is_file() and (lib_dir / "codegen_wave.py").is_file():
        try:
            from ..codegen_multirung import parse_rungs_spec as _parse_rungs
            from ..codegen_wave import SUPPORTED_RUNGS as _SUP_RUNGS

            r_all = _parse_rungs("all")
            for req_r in ("r0_dp4a", "r0b_volta", "r1_turing", "r2_ampere_dc", "r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                if req_r not in r_all or req_r not in _SUP_RUNGS:
                    errs.append(
                        f"RUNGS_ALL_MISSING_SUBRUNG: `{req_r}` missing from `SUPPORTED_RUNGS` / `parse_rungs_spec('all')` "
                        "(all 9 target rungs sm_61..sm_121a including Volta & Ampere DC must be in `--rungs all`)."
                    )
        except Exception as exc:
            errs.append(f"RUNGS_ALL_MISSING_SUBRUNG: failed live rungs check: {exc}")

    # 14. `bundle-autotune` must pass real Split-K `n_splits` and non-trivial shapes for non-GEMM ops
    if is_live_skill and (lib_dir / "codegen_autotune.py").is_file():
        try:
            import inspect as _insp

            from ..codegen_autotune import _scalar_arg_expr as _sae

            sig_p = _insp.signature(_sae).parameters
            if "split_k" not in sig_p:
                errs.append(
                    "AUTOTUNE_FAKE_SCALAR_OR_SPLITK: `codegen_autotune._scalar_arg_expr` lacks `split_k` parameter "
                    "(Split-K kernels launch with `gridDim.z=sk` while receiving bogus `n_splits=1`)."
                )
            else:
                _, sk_val = _sae({"name": "n_splits", "c_type": "int"}, m_dim=64, n_dim=4096, k_dim=4096, split_k=4)
                if sk_val.strip("uUlL") != "4":
                    errs.append(
                        f"AUTOTUNE_FAKE_SCALAR_OR_SPLITK: `_scalar_arg_expr(n_splits, split_k=4)` returned `{sk_val}` != `4`."
                    )
            for pnm, min_v in (("seq_len", 64), ("vocab_size", 1024), ("hidden_size", 256), ("n_q_heads", 4), ("n_kv_heads", 2)):
                _, pv = _sae({"name": pnm, "c_type": "int"}, m_dim=64, n_dim=4096, k_dim=4096)
                try:
                    iv = int(pv.rstrip("uUlL"))
                except ValueError:
                    iv = 0
                if iv < min_v:
                    errs.append(
                        f"AUTOTUNE_FAKE_SCALAR_OR_SPLITK: `_scalar_arg_expr({pnm})` returned `{pv}` (< {min_v}); "
                        "non-GEMM autotune must benchmark realistic shapes, never `1`."
                    )
        except Exception as exc:
            errs.append(f"AUTOTUNE_FAKE_SCALAR_OR_SPLITK: failed live autotune scalar check: {exc}")

    # 15. C11 FFI (`cg_bundle_api.h`) must resolve launch info per-symbol and expose C11 variant selection + autotune cache
    if is_live_skill and (lib_dir / "codegen_bundle_api.py").is_file():
        try:
            from ..codegen_bundle_api import render_cg_bundle_api_h as _render_api_h

            api_h_txt = _render_api_h()
            if "cg_bundle_symbol_launch_info" not in api_h_txt:
                errs.append(
                    "C11_API_VARIANT_LAUNCH_GAP: `cg_bundle_api.h` lacks `cg_bundle_symbol_launch_info(const char* symbol, ...)` "
                    "(calling `cg_launch_role_checked` with v1+ currently launches with v0's `threads_per_cta`!)."
                )
            elif "cg_bundle_role_launch_info(role" in api_h_txt.split("cg_launch_role_checked", 1)[-1]:
                errs.append(
                    "C11_API_VARIANT_LAUNCH_GAP: `cg_launch_role_checked` still reads `cg_bundle_role_launch_info(role, ...)` "
                    "instead of `cg_bundle_symbol_launch_info(symbol, ...)`."
                )
            if "cg_bundle_select_variant_c" not in api_h_txt:
                errs.append(
                    "C11_API_VARIANT_LAUNCH_GAP: `cg_bundle_api.h` lacks pure C11 `cg_bundle_select_variant_c(...)` "
                    "(needed by Rust FFI / C11 callers without C++20 `dispatch.hpp`)."
                )
            if "autotune" not in api_h_txt.lower() and "cached_winner" not in api_h_txt.lower():
                errs.append(
                    "C11_API_VARIANT_LAUNCH_GAP: `cg_bundle_api.h` has no C11 hook to load/apply `autotune_cache.json` winners."
                )
            for req_c11 in (
                "cg_bundle_role_owns_symbol",
                "cg_bundle_set_cached_winner_for_shape",
                "cg_bundle_clear_autotune_cache",
            ):
                if req_c11 not in api_h_txt:
                    errs.append(
                        f"C11_API_VARIANT_LAUNCH_GAP: `cg_bundle_api.h` is missing required C11 symbol `{req_c11}`."
                    )
        except Exception as exc:
            errs.append(f"C11_API_VARIANT_LAUNCH_GAP: failed C11 API inspection: {exc}")

    # 16. KV codec registry must wire primary `k5v5` producer (`norm_quant`) and `attn_verify` for all low-bit KV tiers
    if is_live_skill and (lib_dir / "codegen_codec_registry.py").is_file():
        try:
            from ..codegen_codec_registry import KV_CODEC_REGISTRY as _KV_REG

            k5_ops = (_KV_REG.get("k5v5") or {}).get("op_modes") or {}
            if "norm_quant" not in k5_ops:
                errs.append(
                    "KV_REGISTRY_OP_MODE_GAP: primary `KV_CODEC_REGISTRY['k5v5']['op_modes']` is missing `'norm_quant'` "
                    "(direct KV producer `qknorm_rope_kvstore` must be wired on `k5v5`, not only `q8`)."
                )
            for cid in ("k3v3", "k4v2", "k4v3", "k5v5_peel_hi4"):
                c_ops = (_KV_REG.get(cid) or {}).get("op_modes") or {}
                if "attn_verify" not in c_ops:
                    errs.append(
                        f"KV_REGISTRY_OP_MODE_GAP: `KV_CODEC_REGISTRY['{cid}']['op_modes']` is missing `'attn_verify'`."
                    )
        except Exception as exc:
            errs.append(f"KV_REGISTRY_OP_MODE_GAP: failed KV registry check: {exc}")

    # 21. Performance gate CLI & live-test wiring check
    if is_live_skill:
        for req_mod in ("codegen_offline_roofline.py", "codegen_hw_calibrate.py", "codegen_perf_gate.py"):
            if not (lib_dir / req_mod).is_file():
                errs.append(f"PERF_GATE_WIRING_GAP: missing `scripts/gpu_diag_lib/{req_mod}`.")
        if diag_py.is_file() and '"codegen-perf-gate"' not in diag_py.read_text(encoding="utf-8", errors="replace"):
            errs.append("PERF_GATE_WIRING_GAP: `codegen-perf-gate` handler missing from `scripts/gpu_diag.py`.")
        pg_test = skill_dir / "scripts" / "tests" / "codegen" / "test_codegen_perf_gate.py"
        if not pg_test.is_file():
            errs.append("PERF_GATE_WIRING_GAP: missing `scripts/tests/codegen/test_codegen_perf_gate.py`.")

    return errs

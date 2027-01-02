"""Codegen 100% kernel/codec closure, TOML SSoT integrity, anti-hardcode, and anti-bypass gates."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from ..config_loader import validate_skill_configs
from .common import (
    _MAX_FAIAL_ARCH_PTX_SKIPS,
    _MAX_TEST_RAW_ARCH_FLAGS,
    _RAW_NVCC_ARCH_RE,
    _TEMPLATE_SUPPRESS_OR_STUB_RE,
)


def _scan_closure_and_ssot_gates(skill_dir: Path, lib_dir: Path, is_live_skill: bool) -> list[str]:
    errs: list[str] = []
    tests_dir_nm = skill_dir / "scripts" / "tests"
    tpl_cuda_for_dup = skill_dir / "templates" / "backends" / "cuda"
    if not tpl_cuda_for_dup.is_dir():
        tpl_cuda_for_dup = skill_dir / "templates" / "cuda"
    # 20. Full 100% kernel, KV codec, weight codec & engine-contract wiring closure (live skill only)
    if is_live_skill and (lib_dir / "codegen_policy.py").is_file() and (lib_dir / "codegen_codec_registry.py").is_file():
        try:
            from ..codegen_bench import render_bench_harness as _render_bh
            from ..codegen_codec_registry import ENGINE_KERNEL_CONTRACT as _ENG_CONTRACT
            from ..codegen_codec_registry import KV_CODEC_REGISTRY as _KV_ALL
            from ..codegen_codec_registry import KV_MODE_TO_CODEC as _KV_M2C
            from ..codegen_codec_registry import canonical_weight_codec_id as _canon_wt
            from ..codegen_policy import synthesize_policies as _synth_all
            from ..codegen_policy_parts.constants import _QUANT_MODE_MAP as _QMAP
            from ..codegen_policy_parts.constants import NORM_EPILOGUES as _NORM_EPIS
            from ..codegen_tool_parts.render import render_kernel_source as _render_ksrc

            def _target_sm_for_mode(q: str) -> str:
                if q in ("dp4a_tiled_gemm", "dp4a_flash_prefill", "dp4a_4row"):
                    return "sm_61"
                if q == "hmma_884":
                    return "sm_70"
                if q in ("imma_8816_s8", "imma_s4_sm75", "bmma_88128_xor", "imma_8832_s4"):
                    return "sm_75"
                if q in ("wgmma_s8_tma", "wgmma_fp8_ws", "tma_wgmma_s8"):
                    return "sm_90a"
                if q in ("tcgen05_s8_tma", "tcgen05_utcimma", "tcgen05_utcomma_fp4"):
                    return "sm_100a"
                if q in ("omma_sf_nvfp4", "omma_sf_mxfp4", "vabsdiff4_int8", "transposed_imma_s8"):
                    return "sm_120a"
                return "sm_89"

            # 20a. Every (op, mode) in _QUANT_MODE_MAP + every NORM_EPILOGUE closes policy -> render -> non-stub bench
            for op_k, qmap in sorted(_QMAP.items()):
                for q_m in sorted(qmap):
                    sm_m = _target_sm_for_mode(q_m)
                    kw_m: dict[str, Any] = {"op": op_k, "sm": sm_m}
                    if op_k == "norm_quant":
                        kw_m["epilogue"] = q_m
                    else:
                        kw_m["quant"] = q_m
                    try:
                        pl_m = _synth_all(**kw_m)
                        cand_m = pl_m["candidates"][0]
                        src_m = _render_ksrc(plan=pl_m, cand=cand_m, kernel_name=f"k_wire_{op_k}_{q_m}")
                        if "__global__" not in src_m:
                            errs.append(f"KERNEL_CLOSURE_GAP: `{op_k}/{q_m}` rendered without `__global__`.")
                        bh_m = _render_bh(
                            plan=pl_m, cand=cand_m, kernel_name=f"k_wire_{op_k}_{q_m}",
                            kernel_include_name="k.cu", bench_filename="b.cu",
                        )
                        if "int main(" not in bh_m or "BENCH_GENERIC_STUB" in bh_m:
                            errs.append(f"KERNEL_CLOSURE_GAP: `{op_k}/{q_m}` has missing/stub bench harness.")
                    except Exception as exc_m:
                        errs.append(f"KERNEL_CLOSURE_GAP: `{op_k}/{q_m}@{sm_m}` failed closure: {exc_m}")

            for ep_m in sorted(_NORM_EPIS):
                try:
                    pl_e = _synth_all(op="norm_quant", epilogue=ep_m, sm="sm_89")
                    cand_e = pl_e["candidates"][0]
                    src_e = _render_ksrc(plan=pl_e, cand=cand_e, kernel_name=f"k_wire_norm_{ep_m}")
                    bh_e = _render_bh(
                        plan=pl_e, cand=cand_e, kernel_name=f"k_wire_norm_{ep_m}",
                        kernel_include_name="k.cu", bench_filename="b.cu",
                    )
                    if "__global__" not in src_e or "int main(" not in bh_e or "BENCH_GENERIC_STUB" in bh_e:
                        errs.append(f"KERNEL_CLOSURE_GAP: `norm_quant/{ep_m}` failed render/bench closure.")
                except Exception as exc_e:
                    errs.append(f"KERNEL_CLOSURE_GAP: `norm_quant/{ep_m}` failed closure: {exc_e}")

            # 20b. Every KV codec in KV_CODEC_REGISTRY + every KV attn_decode/attn_verify mode wired bidirectionally
            for cid, cmeta in sorted(_KV_ALL.items()):
                om = cmeta.get("op_modes") or {}
                if not om:
                    errs.append(f"KV_CODEC_CLOSURE_GAP: `KV_CODEC_REGISTRY['{cid}']` has empty `op_modes`.")
                for op_k, mode_v in om.items():
                    valid_set = set(_NORM_EPIS) if op_k == "norm_quant" else set(_QMAP.get(op_k) or {})
                    if mode_v not in valid_set:
                        errs.append(
                            f"KV_CODEC_CLOSURE_GAP: `KV_CODEC_REGISTRY['{cid}'].op_modes['{op_k}']='{mode_v}'` "
                            "is not a registered mode."
                        )
            for op_k in ("attn_decode", "attn_verify"):
                for q_m in sorted(_QMAP.get(op_k) or {}):
                    if q_m in ("mla_decode", "swa_decode", "retrieve_2stage", "bmma_1b_screen", "softcap_sinks"):
                        continue
                    if q_m not in _KV_M2C:
                        errs.append(
                            f"KV_CODEC_CLOSURE_GAP: `{op_k}/{q_m}` is missing from `KV_MODE_TO_CODEC`."
                        )

            # 20c. Every weight mode in imma/imma_s4/gemv maps to canonical_weight_codec_id + ENGINE_KERNEL_CONTRACT closure
            for op_k in ("imma", "imma_s4", "gemv"):
                for q_m in sorted(_QMAP.get(op_k) or {}):
                    if _canon_wt(q_m) is None:
                        errs.append(
                            f"WEIGHT_CODEC_CLOSURE_GAP: `{op_k}/{q_m}` has no `canonical_weight_codec_id` mapping."
                        )
            for ent in _ENG_CONTRACT:
                op_k = str(ent.get("op") or "")
                modes_e = list(ent.get("modes") or ([ent.get("quant")] if ent.get("quant") else []))
                valid_set = set(_NORM_EPIS) if op_k == "norm_quant" else set(_QMAP.get(op_k) or {})
                for mv in modes_e:
                    if mv and valid_set and mv not in valid_set:
                        errs.append(
                            f"ENGINE_CONTRACT_CLOSURE_GAP: `ENGINE_KERNEL_CONTRACT[{ent.get('role') or ent.get('id')}]` "
                            f"references unknown `{op_k}/{mv}`."
                        )
        except Exception as exc:
            errs.append(f"KERNEL_CLOSURE_GAP: failed full kernel/KV/weight closure check: {exc}")

    # 24. Declarative `config/*.toml` SSoT referential integrity check
    if is_live_skill or (skill_dir / "config").is_dir():
        errs.extend(validate_skill_configs(skill_dir))

    # 24b. Anti-hardcode SSoT regression gate: ban hardcoded candidate dicts, `@prim` tags, `@section` tags, and `isa_map` in Python
    for cand_fn in ("candidates_imma.py", "candidates_ops.py"):
        cand_p = lib_dir / "codegen_policy_parts" / cand_fn
        if cand_p.is_file():
            try:
                ct = ast.parse(cand_p.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                ct = None
            if ct is not None:
                for node in ast.walk(ct):
                    if isinstance(node, ast.Dict):
                        kv = {
                            k.value: v
                            for k, v in zip(node.keys, node.values, strict=False)
                            if isinstance(k, ast.Constant) and isinstance(k.value, str)
                        }
                        if (
                            {"threads", "max_regs", "min_ctas"}.issubset(kv.keys())
                            and all(isinstance(kv[rk], ast.Constant) and isinstance(kv[rk].value, int) for rk in ("threads", "max_regs", "min_ctas"))
                        ):
                            errs.append(
                                f"CONFIG_SSOT_HARDCODE_REGRESSION: `codegen_policy_parts/{cand_fn}:{node.lineno}` "
                                "hardcodes candidate tile/reg/CTA dict in Python — define presets in `config/candidates.toml`."
                            )
                            break

    prim_py = lib_dir / "codegen_tool_parts" / "primitives.py"
    prim_cuh_p = tpl_cuda_for_dup / "arch_primitives.cuh"
    if prim_py.is_file() and prim_cuh_p.is_file():
        disk_prims = set(re.findall(r"^\s*//\s*@prim:begin\s+(\S+)", prim_cuh_p.read_text(encoding="utf-8", errors="replace"), re.MULTILINE))
        if disk_prims:
            try:
                pt = ast.parse(prim_py.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                pt = None
            if pt is not None:
                leaked_p = sorted({
                    n.value for n in ast.walk(pt)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in disk_prims
                })
                if leaked_p:
                    errs.append(
                        f"CONFIG_SSOT_HARDCODE_REGRESSION: `codegen_tool_parts/primitives.py` hardcodes {len(leaked_p)} `@prim` tag(s) "
                        f"({', '.join(leaked_p[:5])}) — move into `config/kernel_wiring.toml`."
                    )

    sec_py = lib_dir / "codegen_tool_parts" / "sections.py"
    if sec_py.is_file() and tpl_cuda_for_dup.is_dir():
        disk_secs: set[str] = set()
        for cp in sorted(tpl_cuda_for_dup.glob("*.cuh")):
            disk_secs.update(re.findall(r"^\s*//\s*@section:begin\s+(\S+)", cp.read_text(encoding="utf-8", errors="replace"), re.MULTILINE))
        if disk_secs:
            try:
                st = ast.parse(sec_py.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                st = None
            if st is not None:
                leaked_s = sorted({
                    n.value for n in ast.walk(st)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in disk_secs
                })
                if leaked_s:
                    errs.append(
                        f"CONFIG_SSOT_HARDCODE_REGRESSION: `codegen_tool_parts/sections.py` hardcodes {len(leaked_s)} `@section` tag(s) "
                        f"({', '.join(leaked_s[:5])}) — move into `config/kernel_wiring.toml`."
                    )

    crb_py = lib_dir / "codegen_regime_basis.py"
    if crb_py.is_file():
        try:
            rt = ast.parse(crb_py.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            rt = None
        if rt is not None:
            for node in ast.walk(rt):
                if isinstance(node, ast.Dict):
                    str_keys = {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                    if str_keys & {"dp4a_4row", "wgmma_s8_tma", "tcgen05_s8_tma", "omma_sf_nvfp4"}:
                        errs.append(
                            f"CONFIG_SSOT_HARDCODE_REGRESSION: `codegen_regime_basis.py:{node.lineno}` "
                            "hardcodes `rung_isa` ISA feature dict in Python — load from `config/rungs.toml` `[rung_isa_required_features]`."
                        )
                        break

    # 24c. NO_HARDCODED_WIRING_SETS: ban hardcoded rung/role/graph/ABI wiring dicts & sets in core orchestrators
    _hardcode_wiring_guards: tuple[tuple[str, set[str], str], ...] = (
        ("codegen_wave.py", {"r0_dp4a", "r2b_ada", "r3_hopper", "r5_bw_rtx"}, "config/rungs.toml"),
        ("codegen_bundle.py", {"bmf_nanoquant_0p5b", "k5v5_paged_verify", "req_rt_dequant_tile"}, "config/bundle_roles.toml"),
        ("codegen_pipeline_api.py", {"CG_PIPE_HAS_NORM_QUANT", "CG_PIPE_HAS_ATTN_DECODE", "proj_fp4_tcgen05"}, "config/bundle_roles.toml"),
        ("codegen_bundle_graph.py", {"train_ce_bwd", "train_grad_norm_clip", "quant_stats_pass1_amax", "requant_stats_slab"}, "config/pipeline_graph.toml"),
        ("codegen_bundle_gate_parts/graph_checks.py", {"scratch_splitk", "scratch_splitkv", "norm_act", "hidden_res"}, "config/pipeline_graph.toml"),
    )
    for rel_py, sentinel_tokens, target_cfg in _hardcode_wiring_guards:
        gp = lib_dir / rel_py
        if not gp.is_file():
            continue
        try:
            gt = ast.parse(gp.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(gt):
            lits: set[str] = set()
            if isinstance(node, ast.Dict):
                lits = {
                    k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
                } | {
                    v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
                }
            elif isinstance(node, (ast.Set, ast.Tuple, ast.List)):
                lits = {e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
            if len(lits & sentinel_tokens) >= 2:
                errs.append(
                    f"NO_HARDCODED_WIRING_SETS: `{rel_py}:{getattr(node, 'lineno', 1)}` "
                    f"hardcodes wiring collection ({', '.join(sorted(lits & sentinel_tokens)[:3])}) — "
                    f"declare in `{target_cfg}`."
                )
                break

    # 25. Anti-bypass / anti-stub / anti-suppression gates across templates, verify.py, and tests
    if tpl_cuda_for_dup.is_dir():
        for cp in sorted(tpl_cuda_for_dup.glob("*.cuh")):
            ctxt = cp.read_text(encoding="utf-8", errors="replace")
            for m_sb in _TEMPLATE_SUPPRESS_OR_STUB_RE.finditer(ctxt):
                lno = ctxt.count("\n", 0, m_sb.start()) + 1
                errs.append(
                    f"TEMPLATE_BYPASS_OR_STUB: `templates/cuda/{cp.name}:{lno}` contains forbidden suppression/stub "
                    f"`{m_sb.group(0).strip()}` — fix root cause instead of suppressing or stubbing."
                )

    ver_p_25 = lib_dir / "codegen_tool_parts" / "verify.py"
    if ver_p_25.is_file():
        vtxt_25 = ver_p_25.read_text(encoding="utf-8", errors="replace")
        if 'sync_summary["skipped"] = "compile_error"' in vtxt_25:
            errs.append(
                "VERIFY_SILENT_BYPASS: `codegen_tool_parts/verify.py` silently skips `sync-check` on `compile_error` "
                "(must fail closed via `SYNC_CHECK_COMPILE_ERROR` when `faial_sync != PASS`)."
            )
        m_sf = re.search(r"_skip_faial_rungs\s*=\s*\{([^}]+)\}", vtxt_25)
        if m_sf:
            n_sf = len(re.findall(r'"[^"]+"|\'[^\']+\'', m_sf.group(1)))
            if n_sf > _MAX_FAIAL_ARCH_PTX_SKIPS:
                errs.append(
                    f"VERIFY_SILENT_BYPASS: `codegen_tool_parts/verify.py` `_skip_faial_rungs` grew to {n_sf} "
                    f"(ceiling={_MAX_FAIAL_ARCH_PTX_SKIPS}; do not add new Faial skips)."
                )

    if tests_dir_nm.is_dir():
        test_raw_arch: list[str] = []
        for tp in sorted(tests_dir_nm.rglob("*.py")):
            if "__pycache__" in tp.parts or "fixtures" in tp.parts or tp.name == "test_codegen_self_gates.py":
                continue
            for lno, ln in enumerate(tp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if _RAW_NVCC_ARCH_RE.search(ln) and "nvcc_arch_flags" not in ln and not ln.strip().startswith("#"):
                    test_raw_arch.append(f"{tp.name}:{lno}")
        raw_t_cap = _MAX_TEST_RAW_ARCH_FLAGS if is_live_skill else 0
        if len(test_raw_arch) > raw_t_cap:
            errs.append(
                f"RAW_NVCC_ARCH_IN_TESTS: `scripts/tests/` has {len(test_raw_arch)} raw `-arch=` flag(s) "
                f"(ceiling={raw_t_cap}; use `*nvcc_arch_flags(arch)`): {', '.join(test_raw_arch[:4])}."
            )

    return errs

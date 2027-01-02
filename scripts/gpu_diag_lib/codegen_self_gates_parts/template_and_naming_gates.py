"""Codegen template hygiene, dead-template, jscpd clone, and canonical naming gates."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from .common import (
    _CODE_BLOB_TOKENS,
    _CUDA_HYBRID_STRUCT_RE,
    _CUDA_POL_ABBREV_RE,
    _LEGACY_INLINE_ALLOW,
    _MAX_BENCH_AUTO_DUMP_FILES,
    _MAX_CUDA_HYBRID_STRUCTS,
    _MAX_CUDA_POL_ABBREV,
    _MAX_TEMPLATE_CLONES,
    _MAX_TEST_WORKFLOW_NAMES,
    _MAX_WRAPPER_NUMERIC_SECTIONS,
    _MAX_WRAPPER_POS_PLACEHOLDERS,
    _PLAN_ID_TEST_NAME_RE,
    _RAW_NVCC_ARCH_RE,
    _SILENT_DIM_NOOP_RE,
    _TEST_WORKFLOW_NAME_RE,
    _WORKFLOW_FILENAME_RE,
    _WRAPPER_NUMERIC_SEC_RE,
    _WRAPPER_POS_PLACEHOLDER_RE,
)


def _scan_template_and_naming_gates(skill_dir: Path, lib_dir: Path, is_live_skill: bool) -> list[str]:
    errs: list[str] = []
    # 7. Silent head_dim overflow no-op returns & runtime blockDim.x leaks in CUDA templates
    tpl_dir = skill_dir / "templates" / "backends" / "cuda"
    if not tpl_dir.is_dir():
        tpl_dir = skill_dir / "templates" / "cuda"
    if tpl_dir.is_dir():
        for cuh in sorted(tpl_dir.glob("*.cuh")):
            rel_s = cuh.relative_to(skill_dir).as_posix()
            for lno, ln in enumerate(cuh.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                st = ln.strip()
                if st.startswith(("//", "*")):
                    continue
                if _SILENT_DIM_NOOP_RE.search(ln):
                    errs.append(
                        f"SILENT_DIM_NOOP_RETURN: `{rel_s}:{lno}` silently returns on unsupported `head_dim` "
                        "(must fail closed via explicit NaN/policy error or chunked support)."
                    )
                if re.search(r"\bblockDim\.[xyz]\b", ln):
                    errs.append(
                        f"RUNTIME_BLOCKDIM_IN_TEMPLATE: `{rel_s}:{lno}` reads runtime `blockDim` instead of "
                        "compile-time `Policy::kThreads` (parameterize `template <typename Policy>` or remove dead helper)."
                    )

    # 8. Dead @prim blocks in arch_primitives.cuh (0 references in scripts/gpu_diag_lib/)
    arch_prim = tpl_dir / "arch_primitives.cuh"
    if arch_prim.is_file() and lib_dir.is_dir():
        cfg_dir_8 = skill_dir / "config"
        lib_blob = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in (
                *sorted(p for p in lib_dir.rglob("*.py") if "__pycache__" not in p.parts),
                *(sorted(cfg_dir_8.rglob("*.toml")) if cfg_dir_8.is_dir() else ()),
            )
        )
        if lib_blob:
            for lno, ln in enumerate(arch_prim.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                m_pr = re.match(r"^\s*//\s*@prim:begin\s+(\S+)", ln)
                if m_pr:
                    tag = m_pr.group(1)
                    if f'"{tag}"' not in lib_blob and f"'{tag}'" not in lib_blob:
                        errs.append(
                            f"DEAD_PRIMITIVE_BLOCK: `templates/cuda/arch_primitives.cuh:{lno}` `@prim {tag}` "
                            "has 0 references in `scripts/gpu_diag_lib/` (remove dead primitive)."
                        )

    # 9. Raw -arch= flags in codegen/driver Python modules (must use nvcc_arch_flags / -gencode for sm_90a..121a)
    if lib_dir.is_dir():
        for py_p in sorted(lib_dir.rglob("*.py")):
            if "__pycache__" in py_p.parts or py_p.name in ("ptxas_tool.py", "cli_parser.py", "kb_search.py", "codegen_self_gates.py"):
                continue
            rel_s = py_p.relative_to(skill_dir).as_posix()
            for lno, ln in enumerate(py_p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if _RAW_NVCC_ARCH_RE.search(ln) and "nvcc_arch_flags" not in ln and not ln.strip().startswith("#"):
                    errs.append(
                        f"RAW_NVCC_ARCH_FLAG: `{rel_s}:{lno}` uses raw `-arch=` instead of `nvcc_arch_flags(...)` / `-gencode`."
                    )

    # 10. Plan-ID leaks in test method names across scripts/tests/
    tests_dir = skill_dir / "scripts" / "tests"
    if tests_dir.is_dir():
        for tp in sorted(tests_dir.rglob("*.py")):
            if "__pycache__" in tp.parts:
                continue
            rel_s = tp.relative_to(skill_dir).as_posix()
            for lno, ln in enumerate(tp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                m_def = re.match(r"^\s*def\s+(test_\w+)\s*\(", ln)
                if m_def and _PLAN_ID_TEST_NAME_RE.search(m_def.group(1)):
                    errs.append(
                        f"PLAN_ID_TEST_NAME: `{rel_s}:{lno}` test `{m_def.group(1)}` embeds an ephemeral plan ID "
                        "(rename by domain/capability)."
                    )

    # 11. Monolithic Python file ceiling (<= 1500 LOC under scripts/)
    scripts_dir = skill_dir / "scripts"
    if scripts_dir.is_dir():
        for py_p in sorted(scripts_dir.rglob("*.py")):
            if "__pycache__" in py_p.parts:
                continue
            loc = len(py_p.read_text(encoding="utf-8", errors="replace").splitlines())
            if loc > 1500:
                rel_s = py_p.relative_to(skill_dir).as_posix()
                errs.append(
                    f"MONOLITH_PY_FILE: `{rel_s}` is {loc} LOC (> 1500 LOC ceiling; split into modular `*_parts/` submodules)."
                )

    # 17. No phase-numbered Python modules (`phase5.py`, `phase6.py`) or plan-prefixed candidate names (`p2_`/`p5_`/`p6_`/`p7_`)
    if lib_dir.is_dir():
        _phase_mod_re = re.compile(r"^phase\d+\.py$", re.IGNORECASE)
        _plan_cand_re = re.compile(r"""["'](?:p[2-9]_[a-z][a-z0-9_]*)""")
        for py_p in sorted(lib_dir.rglob("*.py")):
            if "__pycache__" in py_p.parts or py_p.name in ("kb_search.py", "codegen_self_gates.py"):
                continue
            rel_s = py_p.relative_to(skill_dir).as_posix()
            if _phase_mod_re.match(py_p.name):
                errs.append(
                    f"PLAN_ID_CANDIDATE_OR_MODULE: `{rel_s}` uses an ephemeral phase filename (rename by domain)."
                )
            for lno, ln in enumerate(py_p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if ln.lstrip().startswith("#"):
                    continue
                m_pc = _plan_cand_re.search(ln)
                if m_pc:
                    errs.append(
                        f"PLAN_ID_CANDIDATE_OR_MODULE: `{rel_s}:{lno}` embeds phase-prefixed candidate/symbol `{m_pc.group(0)[1:]}` "
                        "(rename by domain/architecture)."
                    )

    # 18. No multi-line C/C++/CUDA/Python template blobs embedded inside Python codegen modules
    if lib_dir.is_dir():
        for py_p in sorted(lib_dir.rglob("*.py")):
            if "__pycache__" in py_p.parts or py_p.name == "codegen_self_gates.py" or "codegen_self_gates_parts" in py_p.parts:
                continue
            rel_lib = py_p.relative_to(lib_dir).as_posix()
            if (
                rel_lib in _LEGACY_INLINE_ALLOW
                or rel_lib.startswith("codegen_bench_parts/")
                or not (py_p.name.startswith("codegen_") or rel_lib.startswith("codegen_"))
            ):
                continue
            rel_s = py_p.relative_to(skill_dir).as_posix()
            src_txt = py_p.read_text(encoding="utf-8", errors="replace")
            try:
                ptree = ast.parse(src_txt)
            except SyntaxError:
                continue
            src_lines = src_txt.splitlines()
            flagged = False
            for node in ast.walk(ptree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and "\n" in node.value:
                    n_ln = len(node.value.splitlines())
                    if n_ln >= 25 and any(tok in node.value for tok in _CODE_BLOB_TOKENS):
                        errs.append(
                            f"INLINE_TEMPLATE_IN_PY: `{rel_s}:{getattr(node, 'lineno', 1)}` embeds a {n_ln}-line "
                            "C/C++/CUDA/Python template blob inside Python (extract to `templates/runtime/` or "
                            "`templates/bindings/` and load + substitute `@@PLACEHOLDER@@`)."
                        )
                        flagged = True
                        break
                elif isinstance(node, ast.JoinedStr):
                    ln0 = getattr(node, "lineno", 1)
                    ln1 = getattr(node, "end_lineno", ln0)
                    span = ln1 - ln0 + 1
                    if span >= 25:
                        seg = "\n".join(src_lines[ln0 - 1 : ln1])
                        if any(tok in seg for tok in _CODE_BLOB_TOKENS):
                            errs.append(
                                f"INLINE_TEMPLATE_IN_PY: `{rel_s}:{ln0}` embeds a {span}-line f-string code template "
                                "inside Python (extract to `templates/` and load + substitute `@@PLACEHOLDER@@`)."
                            )
                            flagged = True
                            break
            if not flagged:
                c_lits = sum(
                    1
                    for ln in src_lines
                    if ln.strip().startswith(('"', "'", 'f"', "f'"))
                    and any(
                        tok in ln
                        for tok in (
                            "#include",
                            "int32_t",
                            "uint32_t",
                            "struct ",
                            "return ",
                            "if (",
                            "for (",
                            "void ",
                            "static ",
                            "extern ",
                        )
                    )
                )
                if c_lits >= 40:
                    errs.append(
                        f"INLINE_TEMPLATE_IN_PY: `{rel_s}` embeds {c_lits} C/C++/CUDA code lines as Python string "
                        "list literals (extract static/semi-static code to `templates/runtime/` or `templates/bindings/`)."
                    )

    # 19. Dead template file check (every backend/common template must be wired)
    tpl_root = skill_dir / "templates"
    if tpl_root.is_dir() and lib_dir.is_dir():
        cfg_dir_19 = skill_dir / "config"
        lib_blob_all = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in (
                *sorted(p for p in lib_dir.rglob("*.py") if "__pycache__" not in p.parts),
                *(sorted(cfg_dir_19.rglob("*.toml")) if cfg_dir_19.is_dir() else ()),
            )
        )
        if lib_blob_all:
            for sub_nm, glob_pat in (
                ("cuda", "skel_*.cuh"),
                ("backends/cuda", "skel_*.cuh"),
                ("runtime", "*"),
                ("common/runtime", "*"),
                ("backends/cuda/runtime", "*"),
                ("bindings", "**/*"),
                ("common/bindings", "**/*"),
                ("bench", "*"),
                ("backends/cuda/bench", "*"),
            ):
                sdir = tpl_root / sub_nm
                if not sdir.is_dir():
                    continue
                for tf in sorted(sdir.glob(glob_pat)):
                    if not tf.is_file() or "__pycache__" in tf.parts:
                        continue
                    if tf.name not in lib_blob_all:
                        rel_t = tf.relative_to(skill_dir).as_posix()
                        errs.append(
                            f"DEAD_TEMPLATE_FILE: `{rel_t}` is never referenced by any module in `scripts/gpu_diag_lib/`."
                        )

    # 22. Strict zero-clone jscpd gate across ALL templates/{backends/cuda,common/runtime}/ (incl. .c/.tmpl)
    tpl_cuda_for_dup = skill_dir / "templates" / "backends" / "cuda"
    if not tpl_cuda_for_dup.is_dir():
        tpl_cuda_for_dup = skill_dir / "templates" / "cuda"
    tpl_dup_exts = {".cu", ".cuh", ".hpp", ".h", ".cpp", ".c", ".tmpl"}
    tpl_dup_files: list[Path] = []
    for sub_name in ("backends/cuda", "common/runtime", "cuda", "runtime", "bench"):
        sub_dir = skill_dir / "templates" / sub_name
        if sub_dir.is_dir():
            tpl_dup_files.extend(
                sorted(p for p in sub_dir.rglob("*") if p.is_file() and p.suffix in tpl_dup_exts)
            )
    if tpl_dup_files:
        try:
            from ..hygiene_tool import _run_jscpd_clones

            dup_rep = _run_jscpd_clones(tpl_dup_files, min_lines=6, min_tokens=50)
            if not dup_rep.get("tool_missing") and not dup_rep.get("error"):
                n_clones = int(dup_rep.get("clones") or 0)
                cap = _MAX_TEMPLATE_CLONES if is_live_skill else 0
                if n_clones > cap:
                    top_d = sorted(dup_rep.get("duplicates") or [], key=lambda x: -int(x.get("lines") or 0))[:3]
                    sample = "; ".join(
                        f"{Path(d['first_file']).name}:{d['first_start']}-{d['first_end']}=={Path(d['second_file']).name}:{d['second_start']}-{d['second_end']}({d['lines']}L)"
                        for d in top_d
                    )
                    errs.append(
                        f"TEMPLATE_CODE_DUPLICATION: `templates/{{cuda,runtime,bench}}/` has {n_clones} jscpd clone(s) "
                        f"(ceiling={cap}, duplicated_lines={int(dup_rep.get('duplicated_lines') or 0)}): {sample}"
                    )
        except Exception as exc:
            errs.append(f"TEMPLATE_CODE_DUPLICATION: failed jscpd scan on `templates/`: {exc}")

    # 23. Canonical naming enforcement (`k_<rung>_<op_domain>_<stage>`, zero auto-dump/numeric/placeholder/workflow names)
    if is_live_skill:
        try:
            from ..codegen_policy import _QUANT_MODE_MAP as _NM_QMAP
            from ..codegen_policy import NORM_EPILOGUES as _NM_EPIS
            from ..codegen_policy_parts.helpers import (
                default_kernel_name,
                validate_canonical_kernel_name,
            )

            for op_k, modes_d in sorted(_NM_QMAP.items()):
                for m_k in sorted(modes_d.keys()):
                    kn = default_kernel_name(op_k, 89, m_k, None)
                    for ve in validate_canonical_kernel_name(kn):
                        errs.append(f"NAMING_KERNEL_CANONICAL: `{op_k}/{m_k}` -> {ve}")
            for ep_k in sorted(_NM_EPIS):
                kn = default_kernel_name("norm_quant", 89, None, ep_k)
                for ve in validate_canonical_kernel_name(kn):
                    errs.append(f"NAMING_KERNEL_CANONICAL: `norm_quant/{ep_k}` -> {ve}")
        except Exception as exc:
            errs.append(f"NAMING_KERNEL_CANONICAL: failed canonical kernel naming audit: {exc}")

    # 23b. Workflow/phase/wave/cycle/shard/mod_N filename gate (strict zero-tolerance, zero exceptions)
    for base_d in (skill_dir / "templates", lib_dir):
        if not base_d.is_dir():
            continue
        for fp in sorted(base_d.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts:
                continue
            rel_s = fp.relative_to(skill_dir).as_posix()
            base_stem = fp.name.split(".", 1)[0]
            wm = _WORKFLOW_FILENAME_RE.search(base_stem)
            if wm:
                errs.append(
                    f"NAMING_WORKFLOW_FILENAME: `{rel_s}` uses banned workflow/dump token `{wm.group(0).strip('_')}` "
                    "— name files by domain/operation."
                )

    # 23c. templates/backends/cuda/bench/ auto-dump naming ratchet (ban `__` / `_0.._N.cu.tmpl`)
    tpl_bench_dir = tpl_cuda_for_dup / "bench" if (tpl_cuda_for_dup / "bench").is_dir() else (skill_dir / "templates" / "bench")
    if tpl_bench_dir.is_dir():
        bad_bench = [
            p.name
            for p in sorted(tpl_bench_dir.glob("*.tmpl"))
            if "__" in p.name or re.search(r"_\d+\.cu\.tmpl$", p.name)
        ]
        bench_cap = _MAX_BENCH_AUTO_DUMP_FILES if is_live_skill else 0
        if len(bad_bench) > bench_cap:
            errs.append(
                f"NAMING_BENCH_AUTODUMP: `templates/bench/` has {len(bad_bench)} auto-dumped `module__fn_N` file(s) "
                f"(ceiling={bench_cap}): {', '.join(bad_bench[:4])}."
            )

    # 23d. runtime numeric wrapper sections (`wcore_00`) & positional `@@P0@@..@@P9@@` ratchets
    rt_dirs_23d = [
        d for d in (skill_dir / "templates" / "common" / "runtime", tpl_cuda_for_dup / "runtime", skill_dir / "templates" / "runtime")
        if d.is_dir()
    ]
    if rt_dirs_23d:
        num_secs: list[str] = []
        pos_phs: list[str] = []
        for tpl_rt_dir in rt_dirs_23d:
            for rp in sorted(tpl_rt_dir.glob("*.tmpl")):
                rtxt = rp.read_text(encoding="utf-8", errors="replace")
                num_secs.extend(f"{rp.name}:{m}" for m in _WRAPPER_NUMERIC_SEC_RE.findall(rtxt))
                pos_phs.extend(f"{rp.name}:{m}" for m in _WRAPPER_POS_PLACEHOLDER_RE.findall(rtxt))
        sec_cap = _MAX_WRAPPER_NUMERIC_SECTIONS if is_live_skill else 0
        if len(num_secs) > sec_cap:
            errs.append(
                f"NAMING_WRAPPER_NUMERIC_SECTION: `templates/runtime/` has {len(num_secs)} anonymous numeric wrapper section(s) "
                f"(ceiling={sec_cap}): {', '.join(num_secs[:4])}."
            )
        pos_cap = _MAX_WRAPPER_POS_PLACEHOLDERS if is_live_skill else 0
        if len(pos_phs) > pos_cap:
            errs.append(
                f"NAMING_WRAPPER_POS_PLACEHOLDER: `templates/runtime/` has {len(pos_phs)} positional `@@P0..9@@` placeholder(s) "
                f"(ceiling={pos_cap}): {', '.join(pos_phs[:4])}."
            )

    # 23e. templates/cuda/*.cuh hybrid `PascalCase_snake` structs & `typename Pol` abbreviation ratchets
    if tpl_cuda_for_dup.is_dir():
        hyb_structs: list[str] = []
        pol_abbrs: list[str] = []
        for cp in sorted(tpl_cuda_for_dup.glob("*.cuh")):
            ctxt = cp.read_text(encoding="utf-8", errors="replace")
            hyb_structs.extend(f"{cp.name}:{m}" for m in _CUDA_HYBRID_STRUCT_RE.findall(ctxt))
            pol_abbrs.extend(f"{cp.name}:Pol" for _ in _CUDA_POL_ABBREV_RE.findall(ctxt))
        hyb_cap = _MAX_CUDA_HYBRID_STRUCTS if is_live_skill else 0
        if len(hyb_structs) > hyb_cap:
            errs.append(
                f"NAMING_CUDA_HYBRID_STRUCT: `templates/cuda/` has {len(hyb_structs)} hybrid `Pascal_snake` struct(s) "
                f"(ceiling={hyb_cap}): {', '.join(hyb_structs[:4])}."
            )
        pol_cap = _MAX_CUDA_POL_ABBREV if is_live_skill else 0
        if len(pol_abbrs) > pol_cap:
            errs.append(
                f"NAMING_CUDA_POLICY_ABBREV: `templates/cuda/` has {len(pol_abbrs)} `typename Pol` abbreviation(s) "
                f"(ceiling={pol_cap}; use canonical `typename Policy`): {', '.join(pol_abbrs[:4])}."
            )

    # 23f. scripts/tests/ workflow/phase/wave/cycle/shard/v3/v4 test method name ratchet
    tests_dir_nm = skill_dir / "scripts" / "tests"
    if tests_dir_nm.is_dir():
        bad_test_wf: list[str] = []
        for tp in sorted(tests_dir_nm.rglob("*.py")):
            if "__pycache__" in tp.parts or "fixtures" in tp.parts:
                continue
            try:
                ttree = ast.parse(tp.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            for node in ast.walk(ttree):
                if isinstance(node, ast.FunctionDef) and node.name.startswith("test_") and _TEST_WORKFLOW_NAME_RE.search(node.name):
                    bad_test_wf.append(f"{tp.name}:{node.name}")
        twf_cap = _MAX_TEST_WORKFLOW_NAMES if is_live_skill else 0
        if len(bad_test_wf) > twf_cap:
            errs.append(
                f"NAMING_TEST_WORKFLOW_ID: `scripts/tests/` has {len(bad_test_wf)} test method(s) with phase/wave/cycle/shard/v3/v4 jargon "
                f"(ceiling={twf_cap}): {', '.join(bad_test_wf[:4])}."
            )

    return errs

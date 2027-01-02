"""Unified warm-Docker wrapper for Faial static analysis (faial-drf + faial-cost + faial-bc).

Solves every verified container/frontend failure mode:
1. Uses the skill-bundled `gpu-triage-faial` image (with comprehensive CUDA 12.x/13.x intrinsic shims baked in)
   over a reusable warm container (`docker exec -i` via `DockerExecSession`, 0 container churn, isolated `TMPDIR`).
2. Runs `/opt/faial/bin/cu-to-json --print-id` once per variant (DRF vs Cost+warp-shims), then folds non-`std::` C++
   `static constexpr` / `VarTemplateSpecializationDecl` constants into `IntegerLiteral`/`CXXBoolLiteralExpr` on the host
   in pure Python (eliminates Z3 hangs, false-positive races, `undefined variable` BC over-approximations, and `-p` RC=125).
3. Injects warp-primitive shims (`__shfl_*_sync`, `__ballot_sync`, `__activemask`, `__match_*_sync`, `__reduce_*_sync`)
   for `faial-cost`/`faial-bc`, eliminating silent `{"kernels": []}` kernel drops on warp-shuffle kernels.
4. Prunes uninstantiated dependent-array templates and non-target `__global__` kernels from JSON AST when `--kernel` is set.
5. Auto-generates thin wrapper `.cu` when `--instantiate` is given for `.cuh` template kernels.
6. Strictly fail-closed on DATA RACE, `{"kernels": []}`, per-kernel `"error"`, `unknowns`, timeouts, `ToolError`,
   and real warnings (`UA:`, `BC:`, `Unsupported loop range`, `Not_implemented`, `D_lang.lower_switch`), while recording
   sound Z3 `QF_BV` bit-vector fallback notices cleanly in `notes` when `status == "drf"` and `unknowns == []`.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .common import (
    DOCKER_DIR,
    FAIAL_DOCKER_IMAGE_DEFAULT,
    get_work_tmp_root,
    parse_mixed_json_objects,
    run_cmd,
)
from .docker_tool import (
    DockerExecSession,
    acquire_docker_session,
    docker_namespace,
    resolve_fail_fast,
    resolve_jobs,
    run_in_docker_session,
)
from .faial_ast import (
    _CAT_JSON_SHIM_SH,
    _FAIAL_FATAL_RE,
    _FAIAL_QF_BV_NOTE_RE,
    _FAIAL_WARN_RE,
    _WARP_SHIMS_CUH,
    _build_template_wrapper,
    _extract_arch_num,
    _parse_block_dim_threads,
    _summarize_faial_error,
    fold_cu_to_json_ast,
)
from .faial_tool_parts.cost_eval import evaluate_cost_mode
from .faial_tool_parts.drf_eval import evaluate_drf_mode
from .verify_cache import (
    acquire_cpu_slot,
    build_verify_cache_key,
    hash_cuda_tu_closure,
    read_verify_cache,
    verify_cache_enabled,
    write_verify_cache,
)

__all__ = [
    "_FAIAL_FATAL_RE",
    "_FAIAL_WARN_RE",
    "_summarize_faial_error",
    "fold_cu_to_json_ast",
    "resolve_faial_backend",
    "run_faial",
]


def resolve_faial_backend(
    *,
    prefer_docker: bool = False,
) -> tuple[str, dict[str, str]]:
    """Resolve Faial execution backend (`host` | `docker`) with strict `host -> docker` fallback.

    Uses native host `faial-drf` + `faial-cost` + `cu-to-json` when all three are installed on PATH
    (unless `prefer_docker=True`), otherwise falls back cleanly to the bundled warm Docker `faial` container.
    """
    if not prefer_docker:
        host_bins = {b: shutil.which(b) for b in ("faial-drf", "faial-cost", "cu-to-json")}
        if all(host_bins.values()):
            return "host", {k: str(v) for k, v in host_bins.items()}
    return "docker", {}


_CTA_BARRIER_SOURCE_RE = re.compile(
    r"\b__syncthreads(?:_count|_and|_or)?\s*\("
    r"|\b(?:bar|barrier)(?:\.cta)?\.(?:sync|arrive)(?:\.aligned)?\b"
)
_ORIG_RUN_CMD = run_cmd
_ORIG_ACQUIRE_DOCKER_SESSION = acquire_docker_session
_ORIG_RUN_IN_DOCKER_SESSION = run_in_docker_session
_ORIG_RESOLVE_FAIAL_BACKEND = resolve_faial_backend


def run_faial(
    target: Path,
    *,
    mode: str = "drf",
    block_dim: str = "128",
    grid_dim: str | None = None,
    arch: str = "sm_89",
    kernel: str | None = None,
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
    params: list[str] | None = None,
    instantiations: list[str] | None = None,
    fold_constexpr: bool = True,
    rules_path: Path | None = None,
    shims_path: Path | None = None,
    timeout_secs: int = 45,
    z3_timeout_ms: int = 15000,
    logic: str | None = None,
    array_name: str | None = None,
    strict_cost: bool = False,
    ua_overfetch_ratio: float = 2.0,
    include_header_kernels: bool = False,
    image: str = FAIAL_DOCKER_IMAGE_DEFAULT,
    auto_build: bool | None = None,
    reuse_mode: str | None = None,
    jobs: int | None = None,
    fail_fast: bool | None = None,
    warp_size: int | None = None,
    bank_count: int | None = None,
    modes_override: list[str] | None = None,
) -> dict[str, Any]:
    """Run Faial (`drf`, `bc`, `ua`, `ua-sat`, `active`, `cost`, or `all`) over a reusable warm Docker session."""
    if not target.exists():
        raise RuntimeError(f"Faial target not found: `{target}`")
    if rules_path is not None and not rules_path.is_file():
        raise RuntimeError(f"Faial `--rules` file not found: `{rules_path}`")
    if shims_path is not None and not shims_path.is_file():
        raise RuntimeError(f"Faial `--shims` file not found: `{shims_path}`")

    inc_dirs = [Path(d).resolve() for d in (include_dirs or [])]
    if target.parent.resolve() not in inc_dirs:
        inc_dirs.append(target.parent.resolve())
    for anc in target.resolve().parents:
        if anc.name in ("src", "csrc") and anc not in inc_dirs:
            inc_dirs.append(anc)
            break

    if modes_override is not None:
        modes_to_run = list(modes_override)
    elif mode == "all":
        modes_to_run = ["drf", "bc", "ua"]
    elif mode == "cost":
        modes_to_run = ["bc", "ua"]
    elif mode in ("drf", "sync", "bc", "ua", "ua-sat", "active", "count"):
        modes_to_run = [mode]
    else:
        raise RuntimeError(f"Unsupported faial mode `{mode}` (expected drf|sync|bc|ua|ua-sat|active|count|cost|all)")

    faial_cache_key: str | None = None
    unmocked = (
        run_cmd is _ORIG_RUN_CMD
        and acquire_docker_session is _ORIG_ACQUIRE_DOCKER_SESSION
        and run_in_docker_session is _ORIG_RUN_IN_DOCKER_SESSION
        and resolve_faial_backend is _ORIG_RESOLVE_FAIAL_BACKEND
    )
    if unmocked and verify_cache_enabled() and reuse_mode is None:
        tu_sha = hash_cuda_tu_closure(target.resolve(), inc_dirs)
        if tu_sha is not None:
            import hashlib as _hl

            extra_hashes: dict[str, str] = {}
            for lbl, ep in (("rules", rules_path), ("shims", shims_path), ("atomic", DOCKER_DIR / "faial_shims" / "cuda" / "atomic")):
                if ep is not None and ep.is_file():
                    extra_hashes[lbl] = _hl.sha256(ep.read_bytes()).hexdigest()
            faial_cache_key = build_verify_cache_key(
                "faial",
                {
                    "tu_sha": tu_sha,
                    "extra": extra_hashes,
                    "ns": docker_namespace(),
                    "image": image,
                    "mode": mode,
                    "arch": arch,
                    "block_dim": str(block_dim),
                    "grid_dim": grid_dim,
                    "kernel": kernel,
                    "defines": sorted(defines or ()),
                    "params": sorted(params or ()),
                    "instantiations": list(instantiations or ()),
                    "fold_constexpr": bool(fold_constexpr),
                    "strict_cost": bool(strict_cost),
                    "ua_overfetch_ratio": float(ua_overfetch_ratio),
                    "include_header_kernels": bool(include_header_kernels),
                    "logic": logic,
                    "array_name": array_name,
                    "warp_size": warp_size,
                    "bank_count": bank_count,
                    "modes_override": list(modes_override) if modes_override is not None else None,
                },
            )
            hit = read_verify_cache(faial_cache_key)
            if hit is not None:
                hit["source"] = str(target.resolve())
                return hit

    tmp_root = get_work_tmp_root()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_faial_", dir=str(tmp_root)))
    exec_tmp = work_dir / "tmp"
    exec_tmp.mkdir(parents=True, exist_ok=True)
    try:
        cat_shim = work_dir / "cu-to-json"
        cat_shim.write_text(_CAT_JSON_SHIM_SH, encoding="utf-8")
        os.chmod(cat_shim, 0o755)

        warp_shim_file = work_dir / "faial_warp_shims.h"

        extra_shims_dir: Path | None = None
        src_cuda_atomic = (DOCKER_DIR / "faial_shims" / "cuda" / "atomic").resolve()
        if src_cuda_atomic.is_file():
            extra_shims_dir = work_dir / "faial_extra_shims"
            dst_cuda_dir = extra_shims_dir / "cuda"
            dst_cuda_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_cuda_atomic, dst_cuda_dir / "atomic")

        actual_target = target.resolve()
        wrapper_used: str | None = None
        if instantiations:
            actual_target = _build_template_wrapper(
                actual_target,
                instantiations,
                str(shims_path.resolve()) if shims_path is not None else None,
                work_dir,
            )
            wrapper_used = str(actual_target)

        required_paths: list[Path] = [target.resolve(), *inc_dirs, work_dir]
        ro_paths: list[Path] = [target.resolve(), *inc_dirs]
        if rules_path is not None:
            required_paths.append(rules_path.resolve())
            ro_paths.append(rules_path.resolve())
        if shims_path is not None:
            required_paths.append(shims_path.resolve())
            ro_paths.append(shims_path.resolve())

        arch_num = _extract_arch_num(arch)
        precomputed_cache: dict[bool, tuple[Path | None, str | None, dict[str, Any]]] = {}
        prefer_docker = (image != FAIAL_DOCKER_IMAGE_DEFAULT) or (reuse_mode is not None)
        faial_backend, host_faial_bins = resolve_faial_backend(prefer_docker=prefer_docker)

        with contextlib.ExitStack() as stack:
            session: DockerExecSession | None = None
            if faial_backend == "docker":
                session = stack.enter_context(
                    acquire_docker_session(
                        "faial",
                        image=image,
                        required_paths=required_paths,
                        rw_paths=[work_dir],
                        ro_paths=ro_paths,
                        reuse_mode=reuse_mode,
                        auto_build=auto_build,
                    )
                )
                docker_meta = session.meta()
            else:
                docker_meta = {
                    "target": "faial",
                    "image": "host_faial",
                    "reuse_mode": "host",
                    "container_id": None,
                    "container_reused": False,
                    "is_managed_image": False,
                }
            patched_faial = bool(
                session is not None
                and docker_meta.get("is_managed_image", docker_meta.get("image") == FAIAL_DOCKER_IMAGE_DEFAULT)
            )
            eff_modes = list(modes_to_run)
            if mode == "all" and patched_faial and "sync" not in eff_modes:
                try:
                    _src_txt = actual_target.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    _src_txt = ""
                if _CTA_BARRIER_SOURCE_RE.search(_src_txt):
                    eff_modes.append("sync")

            eff_fail_fast = resolve_fail_fast(fail_fast)
            cancel_event: threading.Event | None = threading.Event() if eff_fail_fast else None

            from .file_routing import docker_paths_cfg, host_paths_cfg
            _d_faial_bin = str(docker_paths_cfg()["faial_bin_dir"])
            _d_faial_lib = str(docker_paths_cfg()["faial_lib_dir"])
            _d_faial_path_tail = str(docker_paths_cfg()["faial_path_tail"])
            _h_faial_lib = str(host_paths_cfg()["faial_lib_dir"])

            def _exec_faial_bin(
                bin_name: str,
                args: list[str],
                *,
                env: dict[str, str],
                timeout: int,
            ) -> subprocess.CompletedProcess[str]:
                cancel_kw: dict[str, Any] = {"cancel_event": cancel_event} if cancel_event is not None else {}
                if session is not None:
                    return run_in_docker_session(
                        session,
                        f"{_d_faial_bin}/{bin_name}",
                        args,
                        timeout=timeout,
                        env=env,
                        **cancel_kw,
                    )
                host_env = {**os.environ, **{k: v for k, v in env.items() if k != "LD_LIBRARY_PATH"}}
                if "PATH" in env:
                    host_env["PATH"] = f"{work_dir}:{os.environ.get('PATH', '')}"
                if Path(_h_faial_lib).is_dir():
                    prev_ld = os.environ.get("LD_LIBRARY_PATH", "")
                    host_env["LD_LIBRARY_PATH"] = f"{_h_faial_lib}:{prev_ld}" if prev_ld else _h_faial_lib
                with acquire_cpu_slot(cancel_event=cancel_event):
                    return run_cmd([host_faial_bins[bin_name], *args], timeout=timeout, env=host_env, **cancel_kw)

            def _get_precomputed_json(for_cost: bool) -> tuple[Path | None, str | None, dict[str, Any]]:
                cache_key = bool(for_cost and not patched_faial)
                if cache_key in precomputed_cache:
                    return precomputed_cache[cache_key]
                clang_flags: list[str] = ["--print-id"]
                if session is None:
                    shims_dir = (DOCKER_DIR / "faial_shims").resolve()
                    if shims_dir.is_dir():
                        clang_flags.extend(["-I", str(shims_dir)])
                        shim_hdr = shims_dir / "gpu_triage_cuda_shims.h"
                        if shim_hdr.is_file():
                            clang_flags.extend(["-include", str(shim_hdr)])
                for d in inc_dirs:
                    clang_flags.extend(["-I", str(d)])
                if extra_shims_dir is not None:
                    clang_flags.extend(["-I", str(extra_shims_dir)])
                clang_flags.extend(["-U__CUDA_ARCH__", f"-D__CUDA_ARCH__={arch_num}"])
                for df in (defines or []):
                    clang_flags.append(f"-D{df}")
                if shims_path is not None:
                    clang_flags.extend(["-include", str(shims_path.resolve())])
                if cache_key:
                    if not warp_shim_file.is_file():
                        warp_shim_file.write_text(_WARP_SHIMS_CUH, encoding="utf-8")
                    clang_flags.extend(["-include", str(warp_shim_file)])

                res = _exec_faial_bin(
                    "cu-to-json",
                    [str(actual_target), *clang_flags],
                    env={
                        "LD_LIBRARY_PATH": _d_faial_lib,
                        "TMPDIR": str(exec_tmp),
                    },
                    timeout=timeout_secs,
                )
                if res.returncode != 0:
                    err_msg = (res.stderr or res.stdout or "").strip()[-400:]
                    precomputed_cache[cache_key] = (None, f"cu-to-json failed (rc={res.returncode}): {err_msg}", {})
                    return precomputed_cache[cache_key]
                try:
                    ast = json.loads(res.stdout)
                except Exception as exc:
                    precomputed_cache[cache_key] = (None, f"cu-to-json emitted invalid JSON: {exc}", {})
                    return precomputed_cache[cache_key]
                folded_ast, meta = fold_cu_to_json_ast(
                    ast,
                    fold_constexpr=fold_constexpr,
                    kernel_filter=(kernel or ""),
                    target_file=str(target.resolve()),
                    include_header_kernels=bool(include_header_kernels),
                )
                out_json = work_dir / ("ast_cost.json" if cache_key else "ast_drf.json")
                out_json.write_text(json.dumps(folded_ast), encoding="utf-8")
                precomputed_cache[cache_key] = (out_json, None, meta)
                return precomputed_cache[cache_key]

            drf_res: dict[str, Any] | None = None
            sync_res: dict[str, Any] | None = None
            cost_results: dict[str, Any] = {}
            failures: list[str] = []
            cost_warnings: list[str] = []
            all_warnings: list[str] = []
            all_notes: list[str] = []
            kernels_analyzed: list[str] = []
            ast_meta: dict[str, Any] = {}

            def _lookup_kmeta(table: dict[str, Any], kname: str) -> Any:
                if kname in table:
                    return table[kname]
                base = kname.split("<", 1)[0].strip()
                if base in table:
                    return table[base]
                short = base.split("::")[-1].strip()
                return table.get(short)

            def _keep_only_bases(nd: Any, keep_set: set[str]) -> Any:
                if not isinstance(nd, dict):
                    return nd
                if "inner" in nd and isinstance(nd["inner"], list):
                    kept_in = []
                    for ch in nd["inner"]:
                        if (
                            isinstance(ch, dict)
                            and ch.get("kind") == "FunctionDecl"
                            and any(isinstance(a, dict) and a.get("kind") == "CUDAGlobalAttr" for a in (ch.get("inner") or []))
                        ):
                            nm = str(ch.get("name") or "")
                            if nm not in keep_set:
                                continue
                        pr = _keep_only_bases(ch, keep_set)
                        if (
                            isinstance(pr, dict)
                            and pr.get("kind") == "FunctionTemplateDecl"
                            and not any(
                                isinstance(s, dict) and s.get("kind") in ("FunctionDecl", "CXXMethodDecl")
                                for s in (pr.get("inner") or [])
                            )
                        ):
                            continue
                        kept_in.append(pr)
                    nd = {**nd, "inner": kept_in}
                return nd

            def _run_cost_helper(
                metric_name: str,
                extra_flags: list[str],
                exec_env_in: dict[str, str],
                *,
                eff_block_dim_in: str | None = None,
            ) -> dict[str, dict[str, Any]]:
                """Run a fast auxiliary `faial-cost` pass (e.g. --warp-size 8/16 or --metric count) on the cached AST."""
                h_args = ["--metric", metric_name, "-b", str(eff_block_dim_in or block_dim), "--json", *extra_flags]
                if warp_size is not None and "--warp-size" not in extra_flags:
                    h_args.extend(["--warp-size", str(warp_size)])
                if bank_count is not None and metric_name == "bc" and "--bank-count" not in extra_flags:
                    h_args.extend(["--bank-count", str(bank_count)])
                if patched_faial:
                    h_args.extend([
                        f"--cu-to-json={cat_shim}",
                        "--ignore-warp-ops",
                        "--opaque-calls=skip-without-arrays",
                        "--allow-ro-indirect-ptrs",
                    ])
                if metric_name == "bc":
                    h_args.append("--bc-delin")
                if grid_dim:
                    h_args.extend(["-g", str(grid_dim)])
                for p in (params or []):
                    h_args.extend(["-p", p])
                h_args.append(str(actual_target))
                try:
                    h_proc = _exec_faial_bin("faial-cost", h_args, env=exec_env_in, timeout=timeout_secs)
                    if h_proc.returncode != 0:
                        return {}
                    h_comb = (h_proc.stdout or "") + "\n" + (h_proc.stderr or "")
                    h_out: dict[str, dict[str, Any]] = {}
                    for h_obj in parse_mixed_json_objects(h_comb):
                        for hk in (h_obj.get("kernels") or []):
                            if isinstance(hk, dict):
                                hkn = str(hk.get("kernel_name") or hk.get("name") or "")
                                if hkn:
                                    h_out[hkn] = hk
                    return h_out
                except Exception:
                    return {}

            precomputed_by_mode: dict[str, tuple[Path | None, str | None, dict[str, Any]]] = {}
            for _m_pre in eff_modes:
                _jp_pre, _pe_pre, _meta_pre = _get_precomputed_json(for_cost=_m_pre not in ("drf", "sync"))
                precomputed_by_mode[_m_pre] = (_jp_pre, _pe_pre, _meta_pre)
                if _meta_pre:
                    ast_meta = _meta_pre

            ph_ks = (ast_meta or {}).get("pruned_header_kernels") or []
            ph_fs = (ast_meta or {}).get("pruned_header_files") or []
            if ph_ks and ph_fs:
                all_notes.append(
                    f"Isolated target file `{target.name}`: skipped {len(ph_ks)} kernel(s) from transitively "
                    f"included header(s) {', '.join(ph_fs[:4])}; pass `--include-header-kernels` to analyze them too."
                )

            def _run_one_mode(
                m: str,
            ) -> tuple[
                str,
                dict[str, Any] | None,
                dict[str, Any] | None,
                dict[str, Any],
                list[str],
                list[str],
                list[str],
                list[str],
                list[str],
            ]:
                drf_res: dict[str, Any] | None = None
                sync_res: dict[str, Any] | None = None
                cost_results: dict[str, Any] = {}
                failures: list[str] = []
                cost_warnings: list[str] = []
                all_warnings: list[str] = []
                all_notes: list[str] = []
                kernels_analyzed: list[str] = []
                exec_tmp_m = work_dir / f"tmp_{m}"
                exec_tmp_m.mkdir(parents=True, exist_ok=True)

                def _mode_result() -> tuple[
                    str,
                    dict[str, Any] | None,
                    dict[str, Any] | None,
                    dict[str, Any],
                    list[str],
                    list[str],
                    list[str],
                    list[str],
                    list[str],
                ]:
                    if eff_fail_fast and cancel_event is not None:
                        if not failures and cancel_event.is_set():
                            return _cancelled_result(int((time.monotonic() - t0) * 1000))
                        if failures:
                            cancel_event.set()
                    return (m, drf_res, sync_res, cost_results, failures, cost_warnings, all_warnings, all_notes, kernels_analyzed)

                def _cancelled_result(elapsed_ms_c: int = 0) -> tuple[
                    str,
                    dict[str, Any] | None,
                    dict[str, Any] | None,
                    dict[str, Any],
                    list[str],
                    list[str],
                    list[str],
                    list[str],
                    list[str],
                ]:
                    if m == "drf":
                        c_drf: dict[str, Any] | None = {"verdict": "CANCELLED", "exit_code": 0, "kernels": [], "races": [], "warnings": [], "notes": [], "elapsed_ms": elapsed_ms_c}
                        return (m, c_drf, None, {}, [], [], [], [], [])
                    if m == "sync":
                        c_sync: dict[str, Any] | None = {"verdict": "CANCELLED", "exit_code": 0, "kernels": [], "divergent": [], "warnings": [], "elapsed_ms": elapsed_ms_c}
                        return (m, None, c_sync, {}, [], [], [], [], [])
                    return (
                        m,
                        None,
                        None,
                        {m: {"verdict": "CANCELLED", "exit_code": 0, "max_numeric_cost": None, "kernels": [], "warnings": [], "elapsed_ms": elapsed_ms_c}},
                        [],
                        [],
                        [],
                        [],
                        [],
                    )

                t0 = time.monotonic()
                is_drf = (m == "drf")
                is_sync = (m == "sync")
                if cancel_event is not None and cancel_event.is_set():
                    return _cancelled_result(0)
                json_path, parse_err, _meta_m = precomputed_by_mode[m]
                if parse_err or json_path is None:
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    failures.append(f"FAIAL_{m.upper()}_PARSE_ERROR: {parse_err}")
                    if is_drf:
                        drf_res = {"verdict": "PARSE_ERROR", "exit_code": 2, "kernels": [], "races": [], "warnings": [], "notes": [], "elapsed_ms": elapsed_ms}
                    elif is_sync:
                        sync_res = {"verdict": "PARSE_ERROR", "exit_code": 2, "kernels": [], "divergent": [], "warnings": [], "elapsed_ms": elapsed_ms}
                    else:
                        cost_results[m] = {"verdict": "PARSE_ERROR", "exit_code": 2, "max_numeric_cost": None, "kernels": [], "warnings": [], "elapsed_ms": elapsed_ms}
                    return _mode_result()

                lb_tbl = (ast_meta or {}).get("kernel_launch_bounds") or {}
                k_present = (ast_meta or {}).get("kernel_names_present") or []
                req_threads = _parse_block_dim_threads(str(block_dim))
                eff_block_dim = str(block_dim)
                if req_threads is not None and k_present:
                    present_lbs = [lb_tbl.get(kn) for kn in k_present]
                    if all(isinstance(v, int) and 0 < v < req_threads for v in present_lbs) and len(set(present_lbs)) == 1:
                        eff_lb = int(present_lbs[0])
                        eff_block_dim = str(eff_lb)
                        note_lb = (
                            f"Launch-bounds clamp: {', '.join(k_present[:3])} declares __launch_bounds__({eff_lb}) "
                            f"< requested -b {block_dim}; analyzing at -b {eff_lb}."
                        )
                        if note_lb not in all_notes:
                            all_notes.append(note_lb)

                exec_env = {
                    "LD_LIBRARY_PATH": _d_faial_lib,
                    "PATH": f"{work_dir}:{_d_faial_path_tail}",
                    "GD_PRECOMPUTED_JSON": str(json_path),
                    "TMPDIR": str(exec_tmp_m),
                }
                if is_drf:
                    bin_name = "faial-drf"
                    tool_args = [
                        f"--cu-to-json={cat_shim}",
                        "-b", eff_block_dim,
                        "--ignore-warp-ops",
                        "--opaque-calls=skip-without-arrays",
                        "--assume-delin",
                        "-t", str(z3_timeout_ms),
                        "--json",
                    ]
                    if patched_faial:
                        tool_args.append("--allow-ro-indirect-ptrs")
                    if grid_dim:
                        tool_args.extend(["-g", str(grid_dim)])
                    if rules_path is not None:
                        tool_args.append(f"--rules={rules_path.resolve()}")
                    # Note: `--kernel` filtering is already enforced cleanly at AST level in
                    # `fold_cu_to_json_ast` (matching both base names like `k_foo` and templated
                    # specs like `k_foo<128, 2>` without `faial-drf`'s exact-name rc=123 mismatch).
                    if logic:
                        tool_args.append(f"--logic={logic}")
                    if array_name:
                        tool_args.append(f"--array={array_name}")
                    for p in (params or []):
                        tool_args.extend(["-p", p])
                    tool_args.append(str(actual_target))
                elif is_sync:
                    bin_name = "faial-sync"
                    tool_args = [
                        "--block-dim", eff_block_dim,
                        "--json",
                    ]
                    if patched_faial:
                        tool_args.extend([
                            f"--cu-to-json={cat_shim}",
                            "--ignore-warp-ops",
                            "--opaque-calls=skip-without-arrays",
                            "--allow-ro-indirect-ptrs",
                        ])
                    if grid_dim:
                        tool_args.extend(["--grid-dim", str(grid_dim)])
                    for p in (params or []):
                        tool_args.extend(["-p", p])
                    tool_args.append(str(actual_target))
                else:
                    bin_name = "faial-cost"
                    tool_args = [
                        "--metric", m,
                        "-b", eff_block_dim,
                        "--json",
                    ]
                    if patched_faial:
                        tool_args.extend([
                            f"--cu-to-json={cat_shim}",
                            "--ignore-warp-ops",
                            "--opaque-calls=skip-without-arrays",
                            "--allow-ro-indirect-ptrs",
                        ])
                    if m == "bc":
                        tool_args.append("--bc-delin")
                    if warp_size is not None:
                        tool_args.extend(["--warp-size", str(warp_size)])
                    if bank_count is not None and m == "bc":
                        tool_args.extend(["--bank-count", str(bank_count)])
                    if grid_dim:
                        tool_args.extend(["-g", str(grid_dim)])
                    for p in (params or []):
                        tool_args.extend(["-p", p])
                    tool_args.append(str(actual_target))

                try:
                    proc = _exec_faial_bin(bin_name, tool_args, env=exec_env, timeout=timeout_secs)
                    timed_out = False
                    stdout_s = proc.stdout or ""
                    stderr_s = proc.stderr or ""
                    combined = stdout_s + "\n" + stderr_s
                    rc = proc.returncode
                except Exception as exc:
                    timed_out = "Timeout" in type(exc).__name__ or "timed out" in str(exc).lower()
                    stdout_s = ""
                    stderr_s = str(exc)
                    combined = stderr_s
                    rc = 124

                elapsed_ms = int((time.monotonic() - t0) * 1000)
                if cancel_event is not None and cancel_event.is_set():
                    return _cancelled_result(elapsed_ms)
                objs = parse_mixed_json_objects(combined)
                # Scan warnings/fatals on stderr (or combined only when no JSON parsed) so filenames like
                # `check-data-race.cu` or JSON `"error"` strings never false-trigger `_FAIAL_FATAL_RE`/`_FAIAL_WARN_RE`.
                diag_text = stderr_s if objs else combined
                qfbv_notes = list(dict.fromkeys(nm.group(0).strip() for nm in _FAIAL_QF_BV_NOTE_RE.finditer(diag_text)))
                raw_warns = list(dict.fromkeys(wm.group(0).strip() for wm in _FAIAL_WARN_RE.finditer(diag_text)))
                fatals = list(dict.fromkeys(re.sub(r"\s+", " ", fm.group(0)).strip() for fm in _FAIAL_FATAL_RE.finditer(diag_text)))
                parsed_kernels: list[dict[str, Any]] = []
                parsed_rejected: list[dict[str, Any]] = []
                for obj in objs:
                    if isinstance(obj.get("kernels"), list):
                        parsed_kernels.extend(k for k in obj["kernels"] if isinstance(k, dict))
                    if isinstance(obj.get("rejected"), list):
                        parsed_rejected.extend(r for r in obj["rejected"] if isinstance(r, dict))

                if is_sync:
                    sync_div: list[str] = []
                    k_names_sync: list[str] = []
                    for sk in parsed_kernels:
                        kn = str(sk.get("name") or sk.get("kernel_name") or "?")
                        k_names_sync.append(kn)
                        if kn not in kernels_analyzed:
                            kernels_analyzed.append(kn)
                        for res_i in (sk.get("results") or []):
                            if not isinstance(res_i, dict):
                                continue
                            prop = str(res_i.get("property") or "?")
                            locs = [str(x) for x in (res_i.get("divergent") or [])]
                            if (res_i.get("is_uniform") is False) or locs:
                                sync_div.append(f"{kn} [{prop}] ({', '.join(locs[:4]) or 'non-uniform'})")
                    for rj in parsed_rejected:
                        sync_div.append(f"rejected:{rj.get('name') or rj.get('kernel_name') or '?'}")
                    if timed_out:
                        s_verdict = "TIMEOUT"
                        failures.append(f"FAIAL_SYNC_TIMEOUT({timeout_secs}s)")
                    elif sync_div:
                        s_verdict = "DIVERGENT"
                        for sd in sync_div[:8]:
                            failures.append(f"FAIAL_SYNC_DIVERGENT: {sd}")
                    elif rc != 0 or fatals or not parsed_kernels:
                        s_verdict = "ERROR"
                        failures.append(f"FAIAL_SYNC_ERROR(rc={rc}): {(fatals[0] if fatals else '0 kernels analyzed')}")
                    else:
                        s_verdict = "PASS"
                    sync_res = {
                        "verdict": s_verdict,
                        "exit_code": rc,
                        "kernels": k_names_sync,
                        "divergent": sync_div,
                        "warnings": raw_warns,
                        "elapsed_ms": elapsed_ms,
                    }
                    return _mode_result()
                if is_drf:
                    drf_res = evaluate_drf_mode(
                        target=target,
                        work_dir=work_dir,
                        json_path=json_path,
                        ast_meta=ast_meta,
                        bin_name=bin_name,
                        tool_args=tool_args,
                        exec_env=exec_env,
                        eff_block_dim=eff_block_dim,
                        lb_tbl=lb_tbl,
                        logic=logic,
                        kernel=kernel,
                        z3_timeout_ms=z3_timeout_ms,
                        timeout_secs=timeout_secs,
                        rc=rc,
                        timed_out=timed_out,
                        elapsed_ms=elapsed_ms,
                        combined=combined,
                        parsed_kernels=parsed_kernels,
                        parsed_rejected=parsed_rejected,
                        fatals=fatals,
                        qfbv_notes=qfbv_notes,
                        raw_warns=raw_warns,
                        failures=failures,
                        all_warnings=all_warnings,
                        all_notes=all_notes,
                        kernels_analyzed=kernels_analyzed,
                        _exec_faial_bin=_exec_faial_bin,
                        _keep_only_bases=_keep_only_bases,
                        _lookup_kmeta=_lookup_kmeta,
                    )
                else:
                    evaluate_cost_mode(
                        m=m,
                        target=target,
                        work_dir=work_dir,
                        json_path=json_path,
                        ast_meta=ast_meta,
                        bin_name=bin_name,
                        tool_args=tool_args,
                        exec_env=exec_env,
                        block_dim=block_dim,
                        eff_block_dim=eff_block_dim,
                        kernel=kernel,
                        strict_cost=strict_cost,
                        ua_overfetch_ratio=ua_overfetch_ratio,
                        patched_faial=patched_faial,
                        timeout_secs=timeout_secs,
                        rc=rc,
                        timed_out=timed_out,
                        elapsed_ms=elapsed_ms,
                        combined=combined,
                        parsed_kernels=parsed_kernels,
                        fatals=fatals,
                        raw_warns=raw_warns,
                        cost_results=cost_results,
                        failures=failures,
                        cost_warnings=cost_warnings,
                        all_warnings=all_warnings,
                        all_notes=all_notes,
                        kernels_analyzed=kernels_analyzed,
                        _exec_faial_bin=_exec_faial_bin,
                        _keep_only_bases=_keep_only_bases,
                        _lookup_kmeta=_lookup_kmeta,
                        _run_cost_helper=_run_cost_helper,
                    )
                return _mode_result()

            eff_jobs = resolve_jobs(jobs, default_cap=4)
            results_by_mode: dict[str, Any] = {}
            if len(eff_modes) > 1 and eff_jobs > 1:
                with ThreadPoolExecutor(max_workers=min(len(eff_modes), eff_jobs)) as pool:
                    fut_to_mode = {pool.submit(_run_one_mode, m): m for m in eff_modes}
                    for fut in as_completed(fut_to_mode):
                        if fut.cancelled():
                            continue
                        m_key = fut_to_mode[fut]
                        res_m = fut.result()
                        results_by_mode[m_key] = res_m
                        if eff_fail_fast and res_m[4]:
                            if cancel_event is not None:
                                cancel_event.set()
                            for other_fut in fut_to_mode:
                                if not other_fut.done():
                                    other_fut.cancel()
                    for m_key in eff_modes:
                        if m_key not in results_by_mode:
                            if m_key == "drf":
                                results_by_mode[m_key] = (m_key, {"verdict": "CANCELLED", "exit_code": 0, "kernels": [], "races": [], "warnings": [], "notes": [], "elapsed_ms": 0}, None, {}, [], [], [], [], [])
                            elif m_key == "sync":
                                results_by_mode[m_key] = (m_key, None, {"verdict": "CANCELLED", "exit_code": 0, "kernels": [], "divergent": [], "warnings": [], "elapsed_ms": 0}, {}, [], [], [], [], [])
                            else:
                                results_by_mode[m_key] = (m_key, None, None, {m_key: {"verdict": "CANCELLED", "exit_code": 0, "max_numeric_cost": None, "kernels": [], "warnings": [], "elapsed_ms": 0}}, [], [], [], [], [])
                mode_outputs = [results_by_mode[m] for m in eff_modes]
            else:
                mode_outputs = []
                for m in eff_modes:
                    res_m = _run_one_mode(m)
                    mode_outputs.append(res_m)
                    if eff_fail_fast and res_m[4] and cancel_event is not None:
                        cancel_event.set()

            cancelled_modes: list[str] = []
            for m_out, m_drf, m_sync, m_cost, m_fails, m_cwarns, m_warns, m_notes, m_ks in mode_outputs:
                if (
                    (m_drf is not None and m_drf.get("verdict") == "CANCELLED")
                    or (m_sync is not None and m_sync.get("verdict") == "CANCELLED")
                    or any(isinstance(v, dict) and v.get("verdict") == "CANCELLED" for v in m_cost.values())
                ):
                    cancelled_modes.append(m_out)
                if m_drf is not None:
                    drf_res = m_drf
                if m_sync is not None:
                    sync_res = m_sync
                cost_results.update(m_cost)
                failures.extend(m_fails)
                for cw in m_cwarns:
                    if cw not in cost_warnings:
                        cost_warnings.append(cw)
                for w in m_warns:
                    if w not in all_warnings:
                        all_warnings.append(w)
                for n in m_notes:
                    if n not in all_notes:
                        all_notes.append(n)
                for kn in m_ks:
                    if kn not in kernels_analyzed:
                        kernels_analyzed.append(kn)

        from .kb_routing import surface_kb_pairs_for_signals

        faial_signals = [str(x) for x in failures] + [str(x) for x in cost_warnings]
        kb_guidance = surface_kb_pairs_for_signals(faial_signals, max_pairs=4)
        result_payload = {
            "kind": "faial",
            "source": str(target.resolve()),
            "wrapper_used": wrapper_used,
            "mode": mode,
            "arch": arch,
            "block_dim": str(block_dim),
            "fold_constexpr": fold_constexpr,
            "ast_meta": ast_meta,
            "toolchain": "host_faial" if faial_backend == "host" else f"docker:{docker_meta.get('image')}",
            "docker": docker_meta,
            "passed": len(failures) == 0,
            "early_exit": bool(cancelled_modes),
            "cancelled_modes": cancelled_modes,
            "cost_warning_count": len(cost_warnings),
            "cost_warnings": cost_warnings,
            "kernels_analyzed": kernels_analyzed,
            "drf": drf_res,
            "sync": sync_res,
            "cost": cost_results,
            "warnings": all_warnings,
            "notes": all_notes,
            "failures": failures,
            "kb_guidance": kb_guidance,
        }
        if (
            faial_cache_key is not None
            and result_payload["passed"]
            and not result_payload["early_exit"]
            and (faial_backend == "host" or bool(docker_meta.get("container_reused")))
        ):
            write_verify_cache(faial_cache_key, result_payload)
        return result_payload
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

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
import time
from pathlib import Path
from typing import Any

from .common import (
    DOCKER_DIR,
    FAIAL_DOCKER_IMAGE_DEFAULT,
    get_work_tmp_root,
    parse_mixed_json_objects,
    run_cmd,
)
from .docker_tool import DockerExecSession, acquire_docker_session, run_in_docker_session


from .faial_ast import (
    _CAT_JSON_SHIM_SH,
    _FAIAL_COST_UNDEF_VAR_RE,
    _FAIAL_COST_UNKNOWN_CALL_RE,
    _FAIAL_COST_UNKNOWN_READ_RE,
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
    image: str = FAIAL_DOCKER_IMAGE_DEFAULT,
    auto_build: bool | None = None,
    reuse_mode: str | None = None,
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

    if mode == "all":
        modes_to_run = ["drf", "bc", "ua"]
    elif mode == "cost":
        modes_to_run = ["bc", "ua"]
    elif mode in ("drf", "bc", "ua", "ua-sat", "active", "count"):
        modes_to_run = [mode]
    else:
        raise RuntimeError(f"Unsupported faial mode `{mode}` (expected drf|bc|ua|ua-sat|active|cost|all)")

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

            def _exec_faial_bin(
                bin_name: str,
                args: list[str],
                *,
                env: dict[str, str],
                timeout: int,
            ) -> subprocess.CompletedProcess[str]:
                if session is not None:
                    return run_in_docker_session(session, f"/opt/faial/bin/{bin_name}", args, timeout=timeout, env=env)
                host_env = {**os.environ, **{k: v for k, v in env.items() if k != "LD_LIBRARY_PATH"}}
                if "PATH" in env:
                    host_env["PATH"] = f"{work_dir}:{os.environ.get('PATH', '')}"
                if Path("/opt/faial/lib").is_dir():
                    prev_ld = os.environ.get("LD_LIBRARY_PATH", "")
                    host_env["LD_LIBRARY_PATH"] = f"/opt/faial/lib:{prev_ld}" if prev_ld else "/opt/faial/lib"
                return run_cmd([host_faial_bins[bin_name], *args], timeout=timeout, env=host_env)

            def _get_precomputed_json(for_cost: bool) -> tuple[Path | None, str | None, dict[str, Any]]:
                if for_cost in precomputed_cache:
                    return precomputed_cache[for_cost]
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
                if for_cost and not patched_faial:
                    if not warp_shim_file.is_file():
                        warp_shim_file.write_text(_WARP_SHIMS_CUH, encoding="utf-8")
                    clang_flags.extend(["-include", str(warp_shim_file)])

                res = _exec_faial_bin(
                    "cu-to-json",
                    [str(actual_target), *clang_flags],
                    env={
                        "LD_LIBRARY_PATH": "/opt/faial/lib",
                        "TMPDIR": str(exec_tmp),
                    },
                    timeout=timeout_secs,
                )
                if res.returncode != 0:
                    err_msg = (res.stderr or res.stdout or "").strip()[-400:]
                    precomputed_cache[for_cost] = (None, f"cu-to-json failed (rc={res.returncode}): {err_msg}", {})
                    return precomputed_cache[for_cost]
                try:
                    ast = json.loads(res.stdout)
                except Exception as exc:
                    precomputed_cache[for_cost] = (None, f"cu-to-json emitted invalid JSON: {exc}", {})
                    return precomputed_cache[for_cost]
                folded_ast, meta = fold_cu_to_json_ast(
                    ast,
                    fold_constexpr=fold_constexpr,
                    kernel_filter=(kernel or ""),
                )
                out_json = work_dir / ("ast_cost.json" if for_cost else "ast_drf.json")
                out_json.write_text(json.dumps(folded_ast), encoding="utf-8")
                precomputed_cache[for_cost] = (out_json, None, meta)
                return precomputed_cache[for_cost]

            drf_res: dict[str, Any] | None = None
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
                            and not any(isinstance(s, dict) and s.get("kind") == "FunctionDecl" for s in (pr.get("inner") or []))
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

            for m in modes_to_run:
                t0 = time.monotonic()
                is_drf = (m == "drf")
                json_path, parse_err, meta = _get_precomputed_json(for_cost=not is_drf)
                if meta:
                    ast_meta = meta
                if parse_err or json_path is None:
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    failures.append(f"FAIAL_{m.upper()}_PARSE_ERROR: {parse_err}")
                    if is_drf:
                        drf_res = {"verdict": "PARSE_ERROR", "exit_code": 2, "kernels": [], "races": [], "warnings": [], "notes": [], "elapsed_ms": elapsed_ms}
                    else:
                        cost_results[m] = {"verdict": "PARSE_ERROR", "exit_code": 2, "max_numeric_cost": None, "kernels": [], "warnings": [], "elapsed_ms": elapsed_ms}
                    continue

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
                    "LD_LIBRARY_PATH": "/opt/faial/lib",
                    "PATH": f"{work_dir}:/opt/faial/bin:/usr/local/bin:/usr/bin:/bin",
                    "GD_PRECOMPUTED_JSON": str(json_path),
                    "TMPDIR": str(exec_tmp),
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

                if is_drf:
                    # Automatic `--logic=QF_BV` retry when Z3 default solver times out on bitwise/modular indexing
                    # (exact bitvector solver is often 5-10x faster on `&`/`^`/`<<`/`>>` SMEM/trellis kernels).
                    def _has_z3_timeout(ks: list[dict[str, Any]], os_to: bool) -> list[str]:
                        out_to = [
                            str(k.get("kernel_name") or k.get("name") or "?")
                            for k in ks
                            if str(k.get("status") or "").lower() == "timeout"
                        ]
                        if os_to and not out_to:
                            out_to.append("<process>")
                        return out_to

                    to_kernels = _has_z3_timeout(parsed_kernels, timed_out)
                    if to_kernels and not logic:
                        retry_args = list(tool_args)
                        retry_args.insert(len(retry_args) - 1, "--logic=QF_BV")
                        t_r0 = time.monotonic()
                        try:
                            r_proc = _exec_faial_bin(bin_name, retry_args, env=exec_env, timeout=timeout_secs)
                            r_timed_out = False
                            r_stdout = r_proc.stdout or ""
                            r_stderr = r_proc.stderr or ""
                            r_combined = r_stdout + "\n" + r_stderr
                            r_rc = r_proc.returncode
                        except Exception as r_exc:
                            r_timed_out = "Timeout" in type(r_exc).__name__ or "timed out" in str(r_exc).lower()
                            r_stdout = ""
                            r_stderr = str(r_exc)
                            r_combined = r_stderr
                            r_rc = 124
                        r_ms = int((time.monotonic() - t_r0) * 1000)
                        r_objs = parse_mixed_json_objects(r_combined)
                        r_kernels = [
                            k for obj in r_objs if isinstance(obj.get("kernels"), list)
                            for k in obj["kernels"] if isinstance(k, dict)
                        ]
                        r_rejected = [
                            r for obj in r_objs if isinstance(obj.get("rejected"), list)
                            for r in obj["rejected"] if isinstance(r, dict)
                        ]
                        if not _has_z3_timeout(r_kernels, r_timed_out) and (r_kernels or r_rejected):
                            timed_out = r_timed_out
                            stdout_s, stderr_s, combined, rc = r_stdout, r_stderr, r_combined, r_rc
                            objs = r_objs
                            diag_text = stderr_s if objs else combined
                            qfbv_notes = list(dict.fromkeys(nm.group(0).strip() for nm in _FAIAL_QF_BV_NOTE_RE.finditer(diag_text)))
                            raw_warns = list(dict.fromkeys(wm.group(0).strip() for wm in _FAIAL_WARN_RE.finditer(diag_text)))
                            fatals = list(dict.fromkeys(re.sub(r"\s+", " ", fm.group(0)).strip() for fm in _FAIAL_FATAL_RE.finditer(diag_text)))
                            parsed_kernels = r_kernels
                            parsed_rejected = r_rejected
                            elapsed_ms += r_ms
                            note_qfbv = (
                                f"Z3 default solver timed out on {', '.join(to_kernels[:3])}; "
                                f"auto-retried with `--logic=QF_BV` ({r_ms}ms)."
                            )
                            if note_qfbv not in all_notes:
                                all_notes.append(note_qfbv)

                    # Mixed-launch-bounds DRF re-verification: if a multi-kernel file was run at `-b 128`
                    # and a kernel declaring `__launch_bounds__(32)` reported a race/error (e.g. impossible
                    # thread t1=(32,0,0)), re-verify that kernel at its real `-b 32` before reporting races.
                    eff_threads = _parse_block_dim_threads(eff_block_dim)
                    if eff_threads is not None and lb_tbl and parsed_kernels and not timed_out and rc in (0, 1):
                        reverify_by_lb: dict[int, set[str]] = {}
                        for k_ent in parsed_kernels:
                            kn_i = str(k_ent.get("kernel_name") or k_ent.get("name") or "")
                            st_i = str(k_ent.get("status") or "").lower()
                            has_issue = bool(k_ent.get("errors") or k_ent.get("races") or (st_i and st_i not in ("drf", "ok", "pass")))
                            if not has_issue or not kn_i:
                                continue
                            k_lb = _lookup_kmeta(lb_tbl, kn_i)
                            if isinstance(k_lb, int) and 0 < k_lb < eff_threads:
                                reverify_by_lb.setdefault(k_lb, set()).add(kn_i.split("<", 1)[0].split("::")[-1].strip())
                        if reverify_by_lb:
                            try:
                                base_ast = json.loads(json_path.read_text(encoding="utf-8"))
                            except Exception:
                                base_ast = None
                            if isinstance(base_ast, dict):
                                replacements: dict[str, dict[str, Any]] = {}
                                for k_lb, base_names in reverify_by_lb.items():
                                    sub_ast = _keep_only_bases(base_ast, base_names)
                                    sub_json = work_dir / f"ast_drf_lb_{k_lb}.json"
                                    sub_json.write_text(json.dumps(sub_ast), encoding="utf-8")
                                    sub_env = {**exec_env, "GD_PRECOMPUTED_JSON": str(sub_json)}
                                    sub_args = list(tool_args)
                                    bi = sub_args.index("-b")
                                    sub_args[bi + 1] = str(k_lb)
                                    try:
                                        sub_p = _exec_faial_bin(bin_name, sub_args, env=sub_env, timeout=timeout_secs)
                                        if sub_p.returncode in (0, 1):
                                            sub_comb = (sub_p.stdout or "") + "\n" + (sub_p.stderr or "")
                                            for sub_obj in parse_mixed_json_objects(sub_comb):
                                                for sk in (sub_obj.get("kernels") or []):
                                                    if isinstance(sk, dict):
                                                        skn = str(sk.get("kernel_name") or sk.get("name") or "")
                                                        if skn:
                                                            replacements[skn] = sk
                                    except Exception:
                                        continue
                                if replacements:
                                    new_parsed: list[dict[str, Any]] = []
                                    for k_ent in parsed_kernels:
                                        kn_i = str(k_ent.get("kernel_name") or k_ent.get("name") or "")
                                        if kn_i in replacements:
                                            rep_k = replacements[kn_i]
                                            k_lb = _lookup_kmeta(lb_tbl, kn_i)
                                            rep_st = str(rep_k.get("status") or "").lower()
                                            rep_ok = not (rep_k.get("errors") or rep_k.get("races")) and (not rep_st or rep_st in ("drf", "ok", "pass"))
                                            if rep_ok:
                                                note_rv = (
                                                    f"Launch-bounds re-verify: {kn_i} declares __launch_bounds__({k_lb}) "
                                                    f"< -b {eff_block_dim}; re-verified at -b {k_lb} -> DRF PASS "
                                                    f"(eliminated impossible tid >= {k_lb} witness)."
                                                )
                                                if note_rv not in all_notes:
                                                    all_notes.append(note_rv)
                                            new_parsed.append(rep_k)
                                        else:
                                            new_parsed.append(k_ent)
                                    parsed_kernels = new_parsed
                                    if all(
                                        not (k.get("errors") or k.get("races") or k.get("unknowns"))
                                        and (not str(k.get("status") or "").strip() or str(k.get("status")).lower() in ("drf", "ok", "pass"))
                                        for k in parsed_kernels
                                    ) and not parsed_rejected and not fatals:
                                        rc = 0

                    races: list[str] = []
                    z3_timeouts: list[str] = []
                    race_witnesses: list[dict[str, Any]] = []
                    unknowns_found: list[str] = []
                    k_names: list[str] = []
                    has_cidd_only_race = False

                    def _extract_witnesses(kn_i: str, err_list: Any) -> tuple[list[str], list[dict[str, Any]], bool]:
                        if not isinstance(err_list, list):
                            return [], [], False
                        summaries: list[str] = []
                        structured: list[dict[str, Any]] = []
                        seen_keys: set[tuple[str, str, str, str, str]] = set()
                        approxs: set[str] = set()
                        for err in err_list:
                            if not isinstance(err, dict):
                                continue
                            approx = str(err.get("approx_analysis") or "EXACT").strip() or "EXACT"
                            approxs.add(approx)
                            ce = err.get("counter_example") or {}
                            t1 = ce.get("task1") or {}
                            t2 = ce.get("task2") or {}
                            loc1_d = t1.get("location") or {}
                            loc2_d = t2.get("location") or {}
                            f1 = str(loc1_d.get("filename") or "")
                            l1 = loc1_d.get("line")
                            f2 = str(loc2_d.get("filename") or "")
                            l2 = loc2_d.get("line")
                            loc1 = f"{Path(f1).name}:{l1}" if f1 and l1 is not None else (f1 or "?")
                            loc2 = f"{Path(f2).name}:{l2}" if f2 and l2 is not None else (f2 or "?")
                            m1 = str(t1.get("mode") or "?")
                            m2 = str(t2.get("mode") or "?")
                            key = (approx, loc1, m1, loc2, m2)
                            if key in seen_keys:
                                continue
                            seen_keys.add(key)
                            lc1 = t1.get("locals") or {}
                            lc2 = t2.get("locals") or {}
                            tid1 = f"({lc1.get('threadIdx.x', '?')},{lc1.get('threadIdx.y', '0')},{lc1.get('threadIdx.z', '0')})"
                            tid2 = f"({lc2.get('threadIdx.x', '?')},{lc2.get('threadIdx.y', '0')},{lc2.get('threadIdx.z', '0')})"
                            idxs = ce.get("indices")
                            idx_s = f"[{','.join(str(x) for x in idxs)}]" if isinstance(idxs, list) and idxs else "?"
                            if loc1 == loc2:
                                desc = f"{kn_i} [{approx}] {loc1} (t1={tid1} {m1} vs t2={tid2} {m2}, idx={idx_s})"
                            else:
                                desc = f"{kn_i} [{approx}] {loc1} (t1={tid1} {m1}) vs {loc2} (t2={tid2} {m2}, idx={idx_s})"
                            summaries.append(desc)
                            structured.append({
                                "kernel": kn_i,
                                "approx_analysis": approx,
                                "loc1": {"filename": f1, "line": l1, "mode": m1, "tid": tid1},
                                "loc2": {"filename": f2, "line": l2, "mode": m2, "tid": tid2},
                                "indices": idxs if isinstance(idxs, list) else [],
                                "summary": desc,
                            })
                        cidd_only = bool(approxs) and approxs.issubset({"CIDD", "CI", "DD"})
                        return summaries, structured, cidd_only

                    for k in parsed_kernels:
                        kn = str(k.get("kernel_name") or k.get("name") or "")
                        if kn:
                            k_names.append(kn)
                            if kn not in kernels_analyzed:
                                kernels_analyzed.append(kn)
                        st = str(k.get("status") or "").lower()
                        raw_errs = k.get("errors") or k.get("races")
                        w_sums, w_struct, cidd_only = _extract_witnesses(kn, raw_errs)
                        if w_struct:
                            race_witnesses.extend(w_struct)
                        if cidd_only:
                            has_cidd_only_race = True
                        if w_sums:
                            races.extend(w_sums)
                        elif raw_errs:
                            races.append(f"{kn}: {raw_errs}")
                        elif st == "timeout":
                            z3_timeouts.append(f"{kn}: z3 timeout ({z3_timeout_ms}ms)")
                        elif st and st not in ("drf", "ok", "pass"):
                            races.append(f"{kn}: {st}")
                        if k.get("unknowns"):
                            unknowns_found.append(f"{kn}: {k.get('unknowns')}")
                    if not parsed_kernels and re.search(r"is DRF!", combined):
                        for km in re.finditer(r"Kernel '([^']+)' is DRF!", combined):
                            if km.group(1) not in kernels_analyzed:
                                kernels_analyzed.append(km.group(1))
                                k_names.append(km.group(1))
                    rejected_summaries: list[str] = []
                    rejected_struct: list[dict[str, Any]] = []
                    for rej in parsed_rejected:
                        r_kn = str(rej.get("kernel_name") or rej.get("name") or "?")
                        r_reason = str(rej.get("reason") or "rejected")
                        r_path = rej.get("path") if isinstance(rej.get("path"), list) else []
                        r_loc = rej.get("location") if isinstance(rej.get("location"), dict) else {}
                        r_fn = str(r_loc.get("filename") or "")
                        r_ln = r_loc.get("line")
                        loc_s = f"{Path(r_fn).name}:{r_ln}" if r_fn and r_ln is not None else r_fn
                        path_s = " -> ".join(str(x) for x in r_path) if r_path else ""
                        detail_parts = [r_reason]
                        if path_s:
                            detail_parts.append(f"via `{path_s}`")
                        if loc_s:
                            detail_parts.append(f"at {loc_s}")
                        r_desc = (
                            f"{r_kn} ({', '.join(detail_parts)}) -> "
                            "define/inline the callee or verify runtime DRF via `gpu_diag.py sanitize` (4/4) + `ncu` (`sass-conflicts`)."
                        )
                        rejected_summaries.append(r_desc)
                        rejected_struct.append({
                            "kernel_name": r_kn,
                            "reason": r_reason,
                            "path": [str(x) for x in r_path],
                            "location": {"filename": r_fn, "line": r_ln},
                            "summary": r_desc,
                        })
                    empty_kernels = (len(k_names) == 0 and rc == 0 and not races and not rejected_summaries)
                    # Downgrade benign Z3 QF_BV fallback warning to `notes` whenever Z3 decided the query cleanly
                    # (DRF or concrete RACE, without timeout, unknown, crash, rejection, or empty kernel list).
                    z3_decided = (
                        not timed_out
                        and rc in (0, 1)
                        and not unknowns_found
                        and not fatals
                        and not empty_kernels
                        and not rejected_summaries
                    )
                    if z3_decided and qfbv_notes:
                        qfbv_set = set(qfbv_notes)
                        warns = [w for w in raw_warns if w not in qfbv_set]
                        for n in qfbv_notes:
                            if n not in all_notes:
                                all_notes.append(n)
                    else:
                        warns = raw_warns
                    for w in warns:
                        if w not in all_warnings:
                            all_warnings.append(w)

                    verdict = "PASS"
                    if timed_out or (z3_timeouts and not races):
                        verdict = "TIMEOUT"
                        if timed_out:
                            failures.append(f"FAIAL_DRF_TIMEOUT({timeout_secs}s)")
                        for zt in z3_timeouts[:4]:
                            failures.append(f"FAIAL_DRF_TIMEOUT: {zt}")
                    elif rejected_summaries and not races and not unknowns_found and not fatals:
                        verdict = "REJECTED"
                        failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:5])
                    elif rc != 0 or races or unknowns_found or fatals:
                        verdict = "RACE" if (races or re.search(r"DATA RACE", combined, re.I)) else ("UNKNOWN" if unknowns_found else "ERROR")
                        if races:
                            for r_desc in races[:4]:
                                failures.append(f"FAIAL_DRF_{verdict}(rc={rc}): {r_desc}")
                            if rejected_summaries:
                                failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:3])
                            if has_cidd_only_race:
                                mut_tbl = (ast_meta or {}).get("kernel_mutable_loop_vars") or {}
                                mut_hits: list[str] = []
                                for w in race_witnesses:
                                    mv = _lookup_kmeta(mut_tbl, str(w.get("kernel") or ""))
                                    if mv:
                                        for vn in mv:
                                            if vn not in mut_hits:
                                                mut_hits.append(vn)
                                if mut_hits:
                                    failures.append(
                                        f"FAIAL_DRF_CIDD_HINT: over-approx [CIDD] likely from loop-carried mutable state "
                                        f"({', '.join(mut_hits[:4])}, e.g. `cur = nxt` / `cur ^= 1`) -> compute buffer slot "
                                        "directly from the loop counter (`int cur = step & 1; int nxt = cur ^ 1;`), "
                                        "or verify via `gpu_diag.py sanitize`."
                                    )
                                else:
                                    failures.append(
                                        "FAIAL_DRF_CIDD_HINT: over-approx [CIDD] on data-dependent index (e.g. __ballot_sync/__popc scatter) -> "
                                        "verify SMEM arrays with `--array <smem_name>` and prove global scatter via `gpu_diag.py sanitize`."
                                    )
                            trans_files = sorted({
                                Path(w["loc1"]["filename"]).name
                                for w in race_witnesses
                                if w.get("loc1", {}).get("filename")
                                and Path(w["loc1"]["filename"]).name != target.name
                            })
                            if trans_files and not kernel:
                                all_notes.append(
                                    f"DRF race witness(es) come from transitively included header(s) {', '.join(trans_files[:4])}: "
                                    "pass `--kernel <name>` to isolate or verify those header(s) directly with their own `-b <block_dim>`."
                                )
                        else:
                            failures.append(f"FAIAL_DRF_{verdict}(rc={rc}): {_summarize_faial_error(combined, fatals, unknowns_found)}")
                        if rejected_summaries:
                            failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:5])
                    elif rejected_summaries:
                        verdict = "REJECTED"
                        failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:5])
                    elif empty_kernels:
                        k_params_drf = (ast_meta or {}).get("kernel_params") or []
                        if k_params_drf:
                            verdict = "DROPPED_KERNEL"
                            p_preview = ", ".join(str(x) for x in k_params_drf[:6])
                            failures.append(
                                f"FAIAL_DRF_DROPPED_KERNEL: target __global__ kernel was present in AST (params={p_preview}) "
                                "but faial-drf returned 0 kernels -> verify runtime DRF via `gpu_diag.py sanitize` (4/4) + `ncu` (`sass-conflicts`)."
                            )
                        else:
                            verdict = "EMPTY_KERNELS"
                            failures.append(
                                "FAIAL_DRF_EMPTY_KERNELS: 0 __global__ kernels analyzed (if targeting a .cuh header, pass `--instantiate 'k<...>(...)'`)."
                            )
                    if warns:
                        failures.extend(f"FAIAL_DRF_WARNING: {w}" for w in warns[:5])
                    drf_res = {
                        "verdict": verdict,
                        "exit_code": rc,
                        "kernels": k_names,
                        "rejected": rejected_struct,
                        "races": races,
                        "race_witnesses": race_witnesses,
                        "unknowns": unknowns_found,
                        "warnings": warns,
                        "notes": qfbv_notes if z3_decided else [],
                        "elapsed_ms": elapsed_ms,
                    }
                else:
                    k_params = set((ast_meta or {}).get("kernel_params") or [])
                    k_widths_tbl = (ast_meta or {}).get("kernel_mem_widths") or {}
                    k_costs: list[dict[str, Any]] = []
                    k_errs: list[str] = []
                    for k in parsed_kernels:
                        kn = str(k.get("kernel_name") or k.get("name") or "")
                        if kn and kn not in kernels_analyzed:
                            kernels_analyzed.append(kn)
                        if "error" in k and k["error"]:
                            k_errs.append(f"{kn}: {k['error']}")
                            k_costs.append({"kernel": kn, "error": str(k["error"])})
                            continue
                        tc_raw = str(k.get("total_cost") if k.get("total_cost") is not None else "").strip()
                        tc_int: int | None = int(tc_raw) if re.fullmatch(r"\d+", tc_raw) else None
                        k_costs.append({
                            "kernel": kn,
                            "total_cost": tc_raw,
                            "numeric_cost": tc_int,
                            "exact_index": int(k.get("exact_index") or 0),
                            "approximate_index": int(k.get("approximate_index") or 0),
                            "total_index": int(k.get("total_index") or 0),
                            "total_loop": int(k.get("total_loop") or 0),
                            "accesses": list(k.get("accesses") or []),
                        })

                    empty_kernels = (len(k_costs) == 0)
                    base_clean = (not timed_out and rc == 0 and not fatals and not empty_kernels and not k_errs)
                    cost_notes: list[str] = []

                    # Hardware sub-warp bank-conflict refinement for 16B (uint4, 4 quarter-warps of 8 threads)
                    # and 8B (uint2, 2 half-warps of 16 threads) SMEM arrays.
                    # Our patched Docker `faial-cost` models 8B/16B SMEM natively in half/quarter-warps on the
                    # primary pass (re-running `--warp-size 8/16` on top would double-divide!). Only record
                    # hardware_warp_size metadata there, while preserving `--warp-size` fallback for unpatched
                    # host `faial-cost` and raw-buffer `reinterpret_cast<uint4*>` (`wide_ptr_cast_bytes`).
                    if m == "bc" and base_clean:
                        native_subwarp = patched_faial
                        need_ws: dict[int, list[dict[str, Any]]] = {}
                        mixed_probe: list[tuple[int, dict[str, Any]]] = []
                        for kc in k_costs:
                            if kc.get("error"):
                                continue
                            km = _lookup_kmeta(k_widths_tbl, kc["kernel"]) or {}
                            sbytes = km.get("smem_bytes") or []
                            wcasts = km.get("wide_ptr_cast_bytes") or []
                            narrow_cast = bool(km.get("has_narrow_ptr_cast"))
                            if native_subwarp:
                                if sbytes == [16] and not narrow_cast:
                                    kc["hardware_warp_size"] = 8
                                    continue
                                if sbytes == [8] and not narrow_cast:
                                    kc["hardware_warp_size"] = 16
                                    continue
                            has_nz = (kc.get("numeric_cost") is not None and kc["numeric_cost"] > 0) or (
                                kc.get("numeric_cost") is None and bool(kc.get("total_cost"))
                            )
                            if not has_nz:
                                continue
                            if not native_subwarp and sbytes == [16] and not narrow_cast:
                                need_ws.setdefault(8, []).append(kc)
                            elif not native_subwarp and sbytes == [8] and not narrow_cast:
                                need_ws.setdefault(16, []).append(kc)
                            elif (not native_subwarp) and (16 in sbytes or 8 in sbytes) and (len(sbytes) > 1 or narrow_cast):
                                ws_p = 8 if 16 in sbytes else 16
                                mixed_probe.append((ws_p, kc))
                            elif (not native_subwarp) and sbytes and (16 in wcasts or 8 in wcasts):
                                ws_p = 8 if 16 in wcasts else 16
                                mixed_probe.append((ws_p, kc))

                        ws_cache: dict[int, dict[str, dict[str, Any]]] = {}
                        for ws_val, kc_list in need_ws.items():
                            sub_map = _run_cost_helper("bc", ["--warp-size", str(ws_val)], exec_env, eff_block_dim_in=eff_block_dim)
                            ws_cache[ws_val] = sub_map
                            for kc in kc_list:
                                hk = sub_map.get(kc["kernel"])
                                if not hk or hk.get("error"):
                                    continue
                                new_raw = str(hk.get("total_cost") if hk.get("total_cost") is not None else "").strip()
                                new_int = int(new_raw) if re.fullmatch(r"\d+", new_raw) else None
                                raw_32 = kc["total_cost"]
                                kc["raw_ws32_cost"] = raw_32
                                kc["hardware_warp_size"] = ws_val
                                kc["total_cost"] = new_raw
                                kc["numeric_cost"] = new_int
                                width_lbl = "16B (uint4/float4)" if ws_val == 8 else "8B (uint2/double)"
                                wf_lbl = "quarter-warp (--warp-size 8)" if ws_val == 8 else "half-warp (--warp-size 16)"
                                note_v = (
                                    f"COST[bc] {kc['kernel']} uses pure {width_lbl} SMEM: evaluated at hardware "
                                    f"{wf_lbl} -> cost={new_raw} (vs 32-thread 4B artifact {raw_32})."
                                )
                                cost_notes.append(note_v)
                                if note_v not in all_notes:
                                    all_notes.append(note_v)

                        for ws_p, kc in mixed_probe:
                            if ws_p not in ws_cache:
                                ws_cache[ws_p] = _run_cost_helper("bc", ["--warp-size", str(ws_p)], exec_env, eff_block_dim_in=eff_block_dim)
                            hk = ws_cache[ws_p].get(kc["kernel"])
                            if hk and not hk.get("error"):
                                p_raw = str(hk.get("total_cost") if hk.get("total_cost") is not None else "").strip()
                                kc["subwarp_probe_cost"] = p_raw
                                if p_raw == "0":
                                    note_m = (
                                        f"COST[bc] {kc['kernel']} mixes 16B/8B and <=4B SMEM: --warp-size {ws_p} gives 0 "
                                        f"(ws=32 cost={kc['total_cost']} may be a 16B/8B quarter-warp artifact or a 2-way 4B conflict) -> "
                                        "verify exact bank conflicts via `ncu` (`sass-conflicts`)."
                                    )
                                    cost_notes.append(note_m)
                                    if note_m not in all_notes:
                                        all_notes.append(note_m)

                    # Classify `faial-cost` warnings BEFORE evaluating exact vs approx-only nonzero cost so that
                    # unmodeled data-dependent reads/intrinsics (`unknown read`, `unknown function call: __popc`,
                    # `@AccessState*`, local loop vars) are cleanly accounted for (`nonparam_warn_count`) and
                    # downgraded to `[NOTE]` on a clean run (never falsely billed as proven exact BC=31).
                    warns: list[str] = []
                    nonparam_vars: list[str] = []
                    nonparam_warn_count = 0
                    param_undef_vars: list[str] = []
                    for w in raw_warns:
                        mur = _FAIAL_COST_UNKNOWN_READ_RE.search(w)
                        if mur and base_clean:
                            rv = f"$read_{mur.group(1)}"
                            if rv not in nonparam_vars:
                                nonparam_vars.append(rv)
                            nonparam_warn_count += 1
                            continue
                        muc = _FAIAL_COST_UNKNOWN_CALL_RE.search(w)
                        if muc and base_clean:
                            cv = f"{muc.group(1)}()"
                            if cv not in nonparam_vars:
                                nonparam_vars.append(cv)
                            nonparam_warn_count += 1
                            continue
                        muv = _FAIAL_COST_UNDEF_VAR_RE.search(w)
                        if muv and base_clean:
                            uv = muv.group(1)
                            is_nonparam = (
                                uv.startswith("@")
                                or bool(re.fullmatch(r"u\d+", uv))
                                or (bool(k_params) and uv not in k_params)
                            )
                            if is_nonparam:
                                if uv not in nonparam_vars:
                                    nonparam_vars.append(uv)
                                nonparam_warn_count += 1
                                continue
                            if uv not in param_undef_vars:
                                param_undef_vars.append(uv)
                        elif muv:
                            uv = muv.group(1)
                            if not uv.startswith("@") and not re.fullmatch(r"u\d+", uv) and (not k_params or uv in k_params):
                                if uv not in param_undef_vars:
                                    param_undef_vars.append(uv)
                            elif uv not in nonparam_vars:
                                nonparam_vars.append(uv)
                        warns.append(w)

                    # In multi-kernel files, isolate per-kernel nonparam warning counts so an unmodeled
                    # `$read_*` warning in one kernel never masks a sibling kernel's proven exact BC or UA.
                    per_kernel_nonparam: dict[str, int] = {}
                    if nonparam_warn_count > 0 and len(k_costs) > 1 and base_clean:
                        try:
                            cost_base_ast = json.loads(json_path.read_text(encoding="utf-8"))
                        except Exception:
                            cost_base_ast = None
                        if isinstance(cost_base_ast, dict):
                            for kc in k_costs:
                                if kc.get("error"):
                                    continue
                                kn_i = str(kc.get("kernel") or "")
                                tc_i = kc.get("numeric_cost")
                                if not kn_i or (tc_i is not None and tc_i <= 0):
                                    per_kernel_nonparam[kn_i] = 0
                                    continue
                                if int(kc.get("approximate_index") or 0) > 0:
                                    per_kernel_nonparam[kn_i] = nonparam_warn_count
                                    continue
                                base_nm = kn_i.split("<", 1)[0].split("::")[-1].strip()
                                sub_ast = _keep_only_bases(cost_base_ast, {base_nm})
                                sub_json = work_dir / f"ast_cost_iso_{m}_{abs(hash(kn_i)) & 0xFFFFFF}.json"
                                sub_json.write_text(json.dumps(sub_ast), encoding="utf-8")
                                sub_env = {**exec_env, "GD_PRECOMPUTED_JSON": str(sub_json)}
                                try:
                                    iso_p = _exec_faial_bin(bin_name, tool_args, env=sub_env, timeout=timeout_secs)
                                    iso_comb = (iso_p.stdout or "") + "\n" + (iso_p.stderr or "")
                                    iso_raw_w = [wm.group(0).strip() for wm in _FAIAL_WARN_RE.finditer(iso_comb)]
                                    iso_np = 0
                                    for iw in iso_raw_w:
                                        if _FAIAL_COST_UNKNOWN_READ_RE.search(iw) or _FAIAL_COST_UNKNOWN_CALL_RE.search(iw):
                                            iso_np += 1
                                        else:
                                            imuv = _FAIAL_COST_UNDEF_VAR_RE.search(iw)
                                            if imuv:
                                                iuv = imuv.group(1)
                                                if iuv.startswith("@") or re.fullmatch(r"u\d+", iuv) or (bool(k_params) and iuv not in k_params):
                                                    iso_np += 1
                                    per_kernel_nonparam[kn_i] = iso_np
                                except Exception:
                                    per_kernel_nonparam[kn_i] = nonparam_warn_count

                    # Recompute numeric/symbolic/exact BC summaries after hardware vector-SMEM refinement.
                    max_numeric_cost: int | None = None
                    symbolic_nonzero_kernels: list[str] = []
                    exact_bc_nonzero_kernels: list[dict[str, Any]] = []
                    approx_only_bc_kernels: list[str] = []
                    data_dep_bc_notes: list[str] = []
                    for kc in k_costs:
                        if kc.get("error"):
                            continue
                        tc_int = kc.get("numeric_cost")
                        tc_raw = str(kc.get("total_cost") or "")
                        k_np = per_kernel_nonparam.get(kc["kernel"], nonparam_warn_count)
                        approx_idx = max(int(kc.get("approximate_index") or 0), k_np)
                        tot_loop = int(kc.get("total_loop") or 0)
                        accs = [a for a in (kc.get("accesses") or []) if isinstance(a, dict)]
                        exact_acc_hits = sorted(
                            [a for a in accs if a.get("exact") and isinstance(a.get("cost"), int) and a["cost"] > 0],
                            key=lambda a: (-int(a.get("cost") or 0), int(a.get("line") or 0)),
                        )
                        data_dep_hits = [a for a in accs if a.get("data_dependent") and not a.get("exact")]
                        if exact_acc_hits:
                            kc["exact_bc_accesses"] = exact_acc_hits
                        if data_dep_hits:
                            kc["data_dependent_accesses"] = data_dep_hits
                            if m == "bc":
                                dd_lbl = ", ".join(
                                    f"{a.get('array', '?')}@{a.get('file', '?')}:{a.get('line', 0)}({a.get('mode', '?')},{a.get('access_bytes', 4)}B)"
                                    for a in data_dep_hits[:4]
                                )
                                data_dep_bc_notes.append(f"{kc['kernel']}: {dd_lbl}")
                        if tc_int is not None:
                            max_numeric_cost = tc_int if max_numeric_cost is None else max(max_numeric_cost, tc_int)
                            if m == "bc" and tc_int > 0:
                                if exact_acc_hits:
                                    # Per-access breakdown proves at least one deterministic bank conflict
                                    # even when another access in the same kernel is data-dependent.
                                    exact_bc_nonzero_kernels.append(kc)
                                elif accs:
                                    # Patch 0009 per-access attribution is present: any nonzero total_cost without
                                    # exact positive entries is purely unmodeled/data-dependent.
                                    if approx_idx > 0 or data_dep_hits:
                                        approx_only_bc_kernels.append(f"{kc['kernel']}={tc_int}(unmodeled={max(approx_idx, len(data_dep_hits))})")
                                    else:
                                        exact_bc_nonzero_kernels.append(kc)
                                else:
                                    # Legacy unpatched faial-cost fallback (no per-access JSON)
                                    is_sim_fallback = approx_idx > 0 and (
                                        (tot_loop == 0 and tc_int <= 31 * approx_idx)
                                        or (tot_loop > 0 and (tc_int % 31 == 0 or k_np > 0))
                                    )
                                    if not is_sim_fallback:
                                        exact_bc_nonzero_kernels.append(kc)
                                    else:
                                        approx_only_bc_kernels.append(f"{kc['kernel']}={tc_int}(unmodeled={approx_idx})")
                        elif tc_raw:
                            symbolic_nonzero_kernels.append(f"{kc['kernel']}={tc_raw[:64]}")
                            if m == "bc":
                                if exact_acc_hits or approx_idx == 0:
                                    exact_bc_nonzero_kernels.append(kc)
                                else:
                                    approx_only_bc_kernels.append(f"{kc['kernel']}={tc_raw[:48]}(unmodeled={approx_idx})")
                    if data_dep_bc_notes:
                        note_dd = (
                            f"COST[bc] data-dependent SMEM gather(s) (potential runtime bank conflicts): {'; '.join(data_dep_bc_notes[:4])}"
                        )
                        cost_notes.append(note_dd)
                        if note_dd not in all_notes:
                            all_notes.append(note_dd)

                    # Global coalescing (UA / UA-SAT) over-fetch analysis:
                    # For element width W in {1,2,4,8,16}B, 100% coalesced 32-thread warp = W 32B sectors/access.
                    uncoalesced_kernels: list[dict[str, Any]] = []
                    if m in ("ua", "ua-sat") and base_clean:
                        count_map: dict[str, dict[str, Any]] | None = None
                        for kc in k_costs:
                            if kc.get("error"):
                                continue
                            tc_int = kc.get("numeric_cost")
                            k_np = per_kernel_nonparam.get(kc["kernel"], nonparam_warn_count)
                            approx_idx = max(int(kc.get("approximate_index") or 0), k_np)
                            tot_idx = int(kc.get("total_index") or 0)
                            tot_loop = int(kc.get("total_loop") or 0)
                            if tc_int is None or tc_int <= 0 or approx_idx > 0:
                                continue
                            km = _lookup_kmeta(k_widths_tbl, kc["kernel"]) or {}
                            denom: int | None = None
                            if tot_loop == 0 and tot_idx > 0:
                                denom = tot_idx
                            elif tot_loop > 0 and int(km.get("smem_decl_count") or 0) == 0:
                                if count_map is None:
                                    count_map = _run_cost_helper("count", [], exec_env, eff_block_dim_in=eff_block_dim)
                                ck = count_map.get(kc["kernel"])
                                c_raw = str(ck.get("total_cost") or "").strip() if ck else ""
                                if re.fullmatch(r"\d+", c_raw) and int(c_raw) > 0:
                                    denom = int(c_raw)
                            if denom and denom > 0:
                                g_max = max(1, int(km.get("global_max_bytes") or 4))
                                ideal_per_acc = float(g_max)
                                sec_per_acc = float(tc_int) / float(denom)
                                ratio = sec_per_acc / ideal_per_acc
                                kc["sectors_per_access"] = round(sec_per_acc, 2)
                                kc["ideal_sectors_per_access"] = ideal_per_acc
                                kc["overfetch_ratio"] = round(ratio, 2)
                                if ratio >= ua_overfetch_ratio:
                                    uncoalesced_kernels.append({
                                        "kernel": kc["kernel"],
                                        "total_cost": tc_int,
                                        "access_count": denom,
                                        "sectors_per_access": round(sec_per_acc, 2),
                                        "ideal_sectors_per_access": ideal_per_acc,
                                        "overfetch_ratio": round(ratio, 2),
                                    })

                    verdict = "PASS"
                    mode_cost_warnings: list[str] = []
                    if timed_out:
                        verdict = "TIMEOUT"
                        failures.append(f"FAIAL_COST_{m.upper()}_TIMEOUT({timeout_secs}s)")
                    elif rc != 0 or fatals:
                        verdict = "ERROR"
                        failures.append(f"FAIAL_COST_{m.upper()}_ERROR(rc={rc}): {_summarize_faial_error(combined, fatals, [])}")
                    elif empty_kernels:
                        if k_params:
                            verdict = "DROPPED_KERNEL"
                            failures.append(
                                f"FAIAL_COST_{m.upper()}_DROPPED_KERNEL: target __global__ kernel was present in AST "
                                "but faial-cost returned `kernels: []` -> verify bank conflicts/coalescing via `ncu` (`sass-conflicts`)."
                            )
                        else:
                            verdict = "EMPTY_KERNELS"
                            failures.append(
                                f"FAIAL_COST_{m.upper()}_EMPTY_KERNELS: faial-cost returned `kernels: []` (RC=0 silent skip is FAIL)."
                            )
                    elif k_errs:
                        verdict = "UNSUPPORTED"
                        failures.extend(f"FAIAL_COST_{m.upper()}_KERNEL_ERROR: {ke}" for ke in k_errs[:5])
                    elif m == "bc" and exact_bc_nonzero_kernels:
                        for ek in exact_bc_nonzero_kernels[:6]:
                            exact_hits = ek.get("exact_bc_accesses") or []
                            loc_detail = ""
                            if exact_hits:
                                loc_detail = " at " + ", ".join(
                                    f"{a.get('array', '?')}@{a.get('file', '?')}:{a.get('line', 0)}"
                                    f"({a.get('mode', '?')},{a.get('access_bytes', 4)}B)={a.get('cost')}"
                                    for a in exact_hits[:4]
                                )
                            cw = (
                                f"FAIAL_COST_BC_NONZERO: {ek['kernel']} has proven exact bank conflicts "
                                f"(cost={ek['total_cost']}{loc_detail}) -> add XOR swizzle or +4B/+16B SMEM padding "
                                "(or verify 0 excessive wavefronts via `ncu` `sass-conflicts`). "
                                "See KB recipe `smem-xor-swizzle-faial-bc-and-cost-proof`."
                            )
                            mode_cost_warnings.append(cw)
                            if cw not in cost_warnings:
                                cost_warnings.append(cw)
                        if strict_cost:
                            verdict = "NONZERO_COST"
                            exact_syms = [
                                f"{ek['kernel']}={str(ek.get('total_cost') or '')[:64]}"
                                for ek in exact_bc_nonzero_kernels
                                if ek.get("numeric_cost") is None
                            ]
                            if exact_syms:
                                failures.append(
                                    f"FAIAL_COST_{m.upper()}_NONZERO(max={max_numeric_cost}, "
                                    f"symbolic={len(exact_syms)}: {exact_syms[0]})"
                                )
                            else:
                                failures.append(f"FAIAL_COST_{m.upper()}_NONZERO(max={max_numeric_cost})")
                        else:
                            verdict = "WARN_NONZERO"
                    elif m in ("ua", "ua-sat") and uncoalesced_kernels:
                        for uk in uncoalesced_kernels[:6]:
                            cw = (
                                f"FAIAL_COST_UA_UNCOALESCED: {uk['kernel']} emits {uk['sectors_per_access']} sectors/access "
                                f"vs {int(uk['ideal_sectors_per_access'])}B coalesced ideal {uk['ideal_sectors_per_access']} "
                                f"({uk['overfetch_ratio']}x over-fetch, total={uk['total_cost']}/{uk['access_count']} accesses) -> "
                                "coalesce inner warp stride or stage via SMEM. "
                                "See KB recipe `vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap`."
                            )
                            mode_cost_warnings.append(cw)
                            if cw not in cost_warnings:
                                cost_warnings.append(cw)
                        if strict_cost:
                            verdict = "UNCOALESCED"
                            top_u = uncoalesced_kernels[0]
                            failures.append(
                                f"FAIAL_COST_{m.upper()}_UNCOALESCED({top_u['kernel']}: "
                                f"{top_u['sectors_per_access']}/{top_u['ideal_sectors_per_access']}={top_u['overfetch_ratio']}x)"
                            )
                        else:
                            verdict = "WARN_UNCOALESCED"

                    for w in warns:
                        if w not in all_warnings:
                            all_warnings.append(w)
                    if warns:
                        failures.extend(f"FAIAL_COST_{m.upper()}_WARNING: {w}" for w in warns[:5])
                    if approx_only_bc_kernels and m == "bc":
                        note_ap = (
                            f"COST[bc] approximate/unmodeled index fallback on {', '.join(approx_only_bc_kernels[:4])} "
                            "(faial-cost substitutes worst-case 31 per data-dependent read/intrinsic; not a proven exact BC) -> "
                            "verify bank conflicts via `ncu` (`sass-conflicts`)."
                        )
                        cost_notes.append(note_ap)
                        if note_ap not in all_notes:
                            all_notes.append(note_ap)
                    remediation_cmd: str | None = None
                    if param_undef_vars:
                        def _suggest_shape(vname: str) -> int:
                            vl = vname.lower()
                            if vl in ("n", "k", "l", "seq_len", "ctx_len", "kv_len", "vocab", "hidden"):
                                return 4096
                            if "stride" in vl or vl in ("m", "d", "head_dim", "hd", "dim", "rows", "cols"):
                                return 128
                            return 128

                        p_flags = " ".join(f"-p {v}={_suggest_shape(v)}" for v in param_undef_vars[:6])
                        k_flag = (
                            f" --kernel {kernel}"
                            if kernel
                            else (f" --kernel {k_costs[0]['kernel']}" if (len(k_costs) > 1 and k_costs[0].get("kernel")) else "")
                        )
                        remediation_cmd = f"gpu_diag.py faial {target} --mode {m} -b {block_dim}{k_flag} {p_flags}"
                        multi_k_hint = (
                            " (multi-kernel file: keep `--kernel <name>` because `-p` errors on kernels lacking that param)"
                            if (len(k_costs) > 1 and not kernel)
                            else ""
                        )
                        note_p = (
                            f"COST[{m}] undefined kernel parameter(s) {', '.join(param_undef_vars[:6])}: "
                            f"re-run `{remediation_cmd}`{multi_k_hint} so faial-cost can simulate exact addresses."
                        )
                        cost_notes.append(note_p)
                        all_notes.append(note_p)
                    if nonparam_vars:
                        note_np = (
                            f"COST[{m}] unmodeled data-dependent/non-param index var(s) {', '.join(nonparam_vars[:4])}: "
                            "cannot be overridden via `-p`; verify bank conflicts/coalescing via `ncu` (`sass-conflicts`)."
                        )
                        cost_notes.append(note_np)
                        all_notes.append(note_np)
                    cost_results[m] = {
                        "verdict": verdict,
                        "exit_code": rc,
                        "max_numeric_cost": max_numeric_cost,
                        "symbolic_nonzero_count": len(symbolic_nonzero_kernels),
                        "symbolic_nonzero_kernels": symbolic_nonzero_kernels,
                        "exact_nonzero_count": len(exact_bc_nonzero_kernels),
                        "approx_only_count": len(approx_only_bc_kernels),
                        "uncoalesced_kernels": uncoalesced_kernels,
                        "cost_warnings": mode_cost_warnings,
                        "kernels": k_costs,
                        "warnings": warns,
                        "notes": cost_notes,
                        "remediation_cmd": remediation_cmd,
                        "elapsed_ms": elapsed_ms,
                    }

        from .kb_routing import surface_kb_pairs_for_signals

        faial_signals = [str(x) for x in failures] + [str(x) for x in cost_warnings]
        kb_guidance = surface_kb_pairs_for_signals(faial_signals, max_pairs=4)
        return {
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
            "cost_warning_count": len(cost_warnings),
            "cost_warnings": cost_warnings,
            "kernels_analyzed": kernels_analyzed,
            "drf": drf_res,
            "cost": cost_results,
            "warnings": all_warnings,
            "notes": all_notes,
            "failures": failures,
            "kb_guidance": kb_guidance,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

#!/usr/bin/env python3
"""Parallel stdlib unittest runner for gpu-profile-triage (ProcessPoolExecutor, zero external deps).

Execution tiers (`--tier`, repeatable, default `all`):
  - `unit`   : Pure CPU Python/TOML/ABI/config/math/mock tests (0 nvcc/faial/GPU; ~10-15s wall).
  - `static` : Offline compiler/formal-proof/AST tests (ptxas-matrix, faial, hygiene, audit, single-op codegen; 0 GPU0).
  - `gpu`    : Focused live RTX/CUDA parity + 4x compute-sanitizer kernel/module tests (runs in bounded `gpu-live` pool).
  - `e2e`    : Heavy multi-rung bundle/CMake/fatbin/autotune/nsys/ncu/Docker-pool integration tests (release gate).
  - `fast`   : Shorthand for `unit` + `static` (same as `--fast`).
  - `all`    : All 4 tiers.

Automatic class-fixture grouping:
  Any TestCase that defines its own `setUpClass` or `tearDownClass` (as opposed to inheriting a lightweight
  shared base) is scheduled as a single unit in one worker so expensive fixture compilation/bundle builds run
  ONCE per class instead of N times across separate worker processes, while still reporting per-method status
  and timings.

Usage:
  python3 scripts/run_tests.py --list-tiers                                 # show tier counts & CPU budgets (core tests; add --codegen for codegen)
  python3 scripts/run_tests.py --tier unit -j 10 -x                         # ~10s inner-loop unit check (excl. codegen by default)
  python3 scripts/run_tests.py --tier unit static -j 10                     # all offline CPU + static checks (excl. codegen by default)
  python3 scripts/run_tests.py --codegen --tier unit static -j 10           # include experimental codegen tests
  python3 scripts/run_tests.py --tier gpu                                   # focused live GPU0 + sanitize tests
  python3 scripts/run_tests.py --tier e2e                                   # heavy multi-rung/bundle/autotune E2E
  python3 scripts/run_tests.py                                              # discover & run core tiers (pass --codegen to include codegen)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import inspect
import json
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

_SKILL_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SKILL_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_diag_lib.test_platform import (  # noqa: E402
    PLATFORM_CHOICES,
    PLATFORMS,
    classify_test_platform,
    format_host_caps_summary,
    missing_capabilities,
    platform_matrix_report,
    probe_host_capabilities,
    resolve_platform_filter,
)

_TESTS_ROOT = _SKILL_ROOT / "scripts" / "tests"
BASE_TEST_GROUPS: tuple[str, ...] = ("audit", "codegen", "faial", "hygiene", "kb", "triage")
TEST_GROUPS: tuple[str, ...] = ("audit", "codegen", "codegen-live", "codegen-all", "faial", "hygiene", "kb", "triage")
EXEC_TIERS: tuple[str, ...] = ("unit", "static", "gpu", "e2e")
TIER_CHOICES: tuple[str, ...] = ("unit", "static", "gpu", "e2e", "fast", "all")
_TIMINGS_CACHE = Path(tempfile.gettempdir()) / "gpu_triage_run_tests_timings.json"

# Exclusive serial tests: require uncontested GPU0 (nsys/ncu/clocks/autotune/gpu_lock) or mutate the shared Docker pool.
_EXCLUSIVE_SERIAL_RE = re.compile(
    r"(?:"
    r"live_sm89_ncu|live_llm_dense_bench_json_and_sol_pct|"
    r"(?:nsys|ncu)_[^.]*_live(?:_|\b)|sass_stalls_live|sass_conflicts_live|"
    r"AutotuneSweepAndSanityF1Tests|AutotuneHonestR1Tests|"
    r"gpu_lock_contention|"
    r"docker_tool_pool|docker_status_and_missing_tag|hygiene_docker_pool"
    r")",
    re.IGNORECASE,
)

# Structural tier patterns (used when a TestCase / test method does not declare explicit `EXEC_TIER`).
_E2E_ID_RE = re.compile(
    r"(?:"
    r"emit_multirung_bundle|all_rungs_bundle|turnkey|regime_all24|mixed_bpw_bundle|mixed_bpw_e2e|"
    r"py_demo_e2e|demo_e2e|autotune_sweep|autotune_honest|CodegenLiveBenchTests|CodegenLiveSiliconTests|"
    r"PlanarExtLiveVerificationTests|SyncTortureLiveTests|CodegenMultiRungTests|BundleGateHardening|"
    r"RuntimeGraphsD1Tests|RuntimeCudaGraphsR1Tests|StrictEdgeGateE2Tests|GateMlaAndUe8m7Sanity|"
    r"live_sm89_ncu|live_llm_dense_bench|(?:nsys|ncu)_[^.]*_live|sass_stalls_live|sass_conflicts_live|"
    r"docker_tool_pool|docker_status_and_missing_tag|hygiene_docker_pool|gpu_lock_contention|"
    r"deep_verify|live_regime_bundle|cmake_fatbins|all_10_frontier|engine_kernel_contract|"
    r"live_and_bundle|FullGraphsD3Tests"
    r")",
    re.IGNORECASE,
)
_E2E_SRC_RE = re.compile(
    r"(?:"
    r"emit_multirung_bundle|build_bundle|autotune_bundle|bundle-build|bundle-autotune|"
    r"nsys-capture|ncu-capture|nsys_capture|ncu_capture|libcg_runtime\.so|cmake\s+--build"
    r")",
    re.IGNORECASE,
)
_GPU_ID_RE = re.compile(
    r"(?:_live(?:_|\b)|live_sm89|live_gpu|live_silicon|racecheck_live|sanitize_clean_live|4x_sanitize|four_tool_sanitize)",
    re.IGNORECASE,
)
_GPU_SRC_RE = re.compile(
    r"(?:"
    r"probe_live_cuda_device|cudaMalloc|compute-sanitizer|run_sanitize|[\"']sanitize[\"']|"
    r"nvcc_arch_flags|[\"']nvcc[\"']|live_gpu|cg_linear_exec|cg_moe_linear_exec|demo_layer_cycle|"
    r"run_codegen_bench|--live\b"
    r")",
    re.IGNORECASE,
)
_STATIC_SRC_RE = re.compile(
    r"(?:"
    r"ptxas-matrix|ptxas_matrix|[\"']faial[\"']|run_faial|[\"']hygiene[\"']|run_hygiene|"
    r"[\"']audit[\"']|run_audit|sass-verify|sass_verify|sync-check|sync_check|"
    r"[\"']codegen[\"']|run_codegen|codegen_emit|emit_codegen|cuobjdump|nvdisasm"
    r")",
    re.IGNORECASE,
)

# Heuristic duration priors (seconds) for LPT scheduling when no timing cache entry exists yet.
_HEAVY_PRIORS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"deep_verify|all_rungs_bundle|turnkey|mixed_bpw", re.IGNORECASE), 150.0),
    (re.compile(r"live_regime_bundle|cmake_fatbins|torture|matrix|autotune", re.IGNORECASE), 45.0),
    (re.compile(r"faial|streamk|all_standalone_render|shared_header|block_ldlq|dequant_tile", re.IGNORECASE), 20.0),
)


def _iter_test_cases(suite: unittest.TestSuite) -> list[unittest.TestCase]:
    out: list[unittest.TestCase] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            out.extend(_iter_test_cases(item))
        else:
            out.append(item)
    return out


def _is_exclusive_serial(test_id: str) -> bool:
    return bool(_EXCLUSIVE_SERIAL_RE.search(test_id))


def _has_own_class_fixture(cls: type[unittest.TestCase]) -> bool:
    """True when the concrete TestCase overrides `setUpClass` or `tearDownClass` directly."""
    return ("setUpClass" in cls.__dict__) or ("tearDownClass" in cls.__dict__)


def _collect_test_source(tc: unittest.TestCase) -> str:
    cls = type(tc)
    meth_name = getattr(tc, "_testMethodName", "")
    meth = getattr(cls, meth_name, None)
    parts: list[str] = []
    if meth is not None:
        try:
            parts.append(inspect.getsource(meth))
        except (OSError, TypeError):
            pass
    if "setUpClass" in cls.__dict__:
        try:
            parts.append(inspect.getsource(cls.setUpClass))
        except (OSError, TypeError):
            pass
    if "_ensure_driver" in cls.__dict__:
        try:
            parts.append(inspect.getsource(cls._ensure_driver))
        except (OSError, TypeError):
            pass
    if "tearDownClass" in cls.__dict__ and len(parts) <= 1:
        try:
            parts.append(inspect.getsource(cls))
        except (OSError, TypeError):
            pass
    return "\n".join(parts)


def _classify_test_tier(tc: unittest.TestCase, *, source_blob: str | None = None) -> str:
    tid = tc.id()
    cls = type(tc)
    meth_name = getattr(tc, "_testMethodName", "")
    meth = getattr(cls, meth_name, None)
    explicit = getattr(meth, "EXEC_TIER", None) or getattr(cls, "EXEC_TIER", None)
    if explicit in EXEC_TIERS:
        return str(explicit)

    blob = source_blob if source_blob is not None else _collect_test_source(tc)

    if _E2E_ID_RE.search(tid) or _E2E_SRC_RE.search(blob):
        return "e2e"
    if _GPU_ID_RE.search(tid) or _GPU_SRC_RE.search(blob):
        return "gpu"
    if _STATIC_SRC_RE.search(blob):
        return "static"
    return "unit"


def _is_live_tier(tier: str) -> bool:
    return tier in ("gpu", "e2e")


def _discover_group_cases(grp: str, *, include_live: bool = False) -> tuple[list[unittest.TestCase], int]:
    """Discover test cases for one group name, returning `(cases, excluded_live_count)`."""
    loader = unittest.TestLoader()
    if grp in ("codegen", "codegen-live", "codegen-all"):
        suite = loader.discover(
            start_dir=str(_TESTS_ROOT / "codegen"),
            pattern="test_*.py",
            top_level_dir=str(_SKILL_ROOT),
        )
        all_cg = _iter_test_cases(suite)
        if grp == "codegen-all" or (grp == "codegen" and include_live):
            return all_cg, 0
        if grp == "codegen-live":
            return [t for t in all_cg if _is_live_tier(_classify_test_tier(t))], 0
        fast_cg = [t for t in all_cg if not _is_live_tier(_classify_test_tier(t))]
        return fast_cg, len(all_cg) - len(fast_cg)
    if grp not in BASE_TEST_GROUPS:
        raise SystemExit(f"Unknown test group `{grp}` (available: {', '.join(TEST_GROUPS)})")
    suite = loader.discover(
        start_dir=str(_TESTS_ROOT / grp),
        pattern="test_*.py",
        top_level_dir=str(_SKILL_ROOT),
    )
    return _iter_test_cases(suite), 0


def _resolve_tiers(tier_args: list[str], *, fast_only: bool) -> set[str]:
    if not tier_args:
        return {"unit", "static"} if fast_only else set(EXEC_TIERS)
    out: set[str] = set()
    for t in tier_args:
        if t == "all":
            out.update(EXEC_TIERS)
        elif t == "fast":
            out.update(("unit", "static"))
        elif t in EXEC_TIERS:
            out.add(t)
        else:
            raise SystemExit(f"Unknown tier `{t}` (available: {', '.join(TIER_CHOICES)})")
    if fast_only:
        out -= {"gpu", "e2e"}
    return out


def _is_codegen_test_id(test_id: str) -> bool:
    return test_id.startswith("scripts.tests.codegen.") or ".tests.codegen." in test_id


def _explicitly_requests_codegen(targets: list[str], groups: list[str]) -> bool:
    cg_groups = {"codegen", "codegen-live", "codegen-all"}
    if any(g in cg_groups for g in groups):
        return True
    for tgt in targets:
        norm = tgt.replace("\\", "/")
        if norm in cg_groups or "tests/codegen/" in norm or "tests.codegen." in norm:
            return True
    return False


def _discover_tests(
    targets: list[str],
    groups: list[str],
    patterns: list[str],
    *,
    allowed_tiers: set[str],
    allowed_platforms: set[str] | None = None,
    host_caps: dict[str, bool] | None = None,
    filter_by_caps: bool = False,
    include_live: bool = False,
    include_codegen: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    loader = unittest.TestLoader()
    raw_cases: list[unittest.TestCase] = []
    excluded_live = 0
    allow_codegen = include_codegen or _explicitly_requests_codegen(targets, groups)
    if groups:
        for grp in groups:
            g_cases, ex_n = _discover_group_cases(grp, include_live=include_live)
            raw_cases.extend(g_cases)
            excluded_live += ex_n
    if not targets and not groups:
        suite = loader.discover(
            start_dir=str(_TESTS_ROOT),
            pattern="test_*.py",
            top_level_dir=str(_SKILL_ROOT),
        )
        raw_cases.extend(_iter_test_cases(suite))
    else:
        for tgt in targets:
            norm = tgt
            if norm in TEST_GROUPS:
                g_cases, ex_n = _discover_group_cases(norm, include_live=include_live)
                raw_cases.extend(g_cases)
                excluded_live += ex_n
                continue
            if norm.endswith(".py"):
                rel = Path(norm).resolve().relative_to(_SKILL_ROOT)
                norm = ".".join(rel.with_suffix("").parts)
            suite = loader.loadTestsFromName(norm)
            raw_cases.extend(_iter_test_cases(suite))

    plat_filter = allowed_platforms if allowed_platforms is not None else set(PLATFORMS)
    seen: set[str] = set()
    metas: list[dict[str, Any]] = []
    excluded_codegen = 0
    excluded_platform = 0
    excluded_unsupported = 0
    missing_cap_counts: dict[str, int] = {}
    for tc in raw_cases:
        tid = tc.id()
        if tid in seen:
            continue
        if not allow_codegen and _is_codegen_test_id(tid):
            excluded_codegen += 1
            continue
        if patterns and not any(p in tid for p in patterns):
            continue
        seen.add(tid)
        cls = type(tc)
        blob = _collect_test_source(tc)
        tier = _classify_test_tier(tc, source_blob=blob)
        if tier not in allowed_tiers:
            if _is_live_tier(tier):
                excluded_live += 1
            continue
        platform, requires = classify_test_platform(tc, tier=tier, source_blob=blob)
        if platform not in plat_filter:
            excluded_platform += 1
            continue
        if filter_by_caps and host_caps is not None:
            miss = missing_capabilities(requires, host_caps)
            if miss:
                excluded_unsupported += 1
                for cap in miss:
                    missing_cap_counts[cap] = missing_cap_counts.get(cap, 0) + 1
                continue
        metas.append({
            "id": tid,
            "class_id": f"{cls.__module__}.{cls.__qualname__}",
            "class_name": cls.__name__,
            "tier": tier,
            "platform": platform,
            "requires": requires,
            "has_class_fixture": _has_own_class_fixture(cls),
            "exclusive_serial": _is_exclusive_serial(tid),
        })
    stats = {
        "excluded_codegen": excluded_codegen,
        "excluded_live": excluded_live,
        "excluded_platform": excluded_platform,
        "excluded_unsupported": excluded_unsupported,
        "missing_cap_counts": dict(sorted(missing_cap_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
    return metas, stats


def _load_timings() -> dict[str, float]:
    try:
        raw = json.loads(_TIMINGS_CACHE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    except (OSError, ValueError):
        pass
    return {}


def _save_timings(timings: dict[str, float], results: list[dict[str, Any]]) -> None:
    if not results:
        return
    merged = dict(timings)
    for r in results:
        if r.get("status") in ("OK", "FAIL"):
            merged[str(r["id"])] = float(r["elapsed_s"])
    try:
        tmp = _TIMINGS_CACHE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(merged, indent=0, sort_keys=True), encoding="utf-8")
        os.replace(tmp, _TIMINGS_CACHE)
    except OSError:
        pass


def _estimate_duration(test_id: str, timings: dict[str, float]) -> float:
    if test_id in timings:
        return timings[test_id]
    for pat, prior in _HEAVY_PRIORS:
        if pat.search(test_id):
            return prior
    return 1.0


def _build_units(
    metas: list[dict[str, Any]],
    timings: dict[str, float],
    *,
    group_class_fixtures: bool,
) -> list[dict[str, Any]]:
    """Group methods sharing a heavy `setUpClass`/`tearDownClass` into one execution unit."""
    units: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    order_keys: list[str] = []

    for m in metas:
        if group_class_fixtures and m["has_class_fixture"]:
            cid = str(m["class_id"])
            if cid not in grouped:
                grouped[cid] = []
                order_keys.append(cid)
            grouped[cid].append(m)
        else:
            units.append({
                "label": m["id"].split(".")[-1],
                "test_ids": [m["id"]],
                "est_s": _estimate_duration(m["id"], timings),
                "grouped": False,
            })

    for cid in order_keys:
        members = grouped[cid]
        m_ids = [m["id"] for m in members]
        if len(m_ids) == 1:
            est = _estimate_duration(m_ids[0], timings)
            label = m_ids[0].split(".")[-1]
            is_grp = False
        else:
            # When grouped, setUpClass runs ONCE rather than N times -> estimate by max + small per-method delta.
            ests = [_estimate_duration(mid, timings) for mid in m_ids]
            est = max(ests) + 0.15 * sum(sorted(ests)[:-1])
            label = f"{members[0]['class_name']} ({len(m_ids)} tests)"
            is_grp = True
        units.append({
            "label": label,
            "test_ids": m_ids,
            "est_s": est,
            "grouped": is_grp,
        })

    units.sort(key=lambda u: (-float(u["est_s"]), u["test_ids"][0]))
    return units


def _init_parallel_worker(active_file: str) -> None:
    if str(_SKILL_ROOT) not in sys.path:
        sys.path.insert(0, str(_SKILL_ROOT))
    if active_file and not os.environ.get("GPU_TRIAGE_JOBS", "").strip():
        os.environ["GPU_TRIAGE_ACTIVE_WORKERS_FILE"] = active_file


def _write_active_workers(path: Path, count: int) -> None:
    try:
        path.write_text(str(max(1, int(count))), encoding="utf-8")
    except OSError:
        pass


class _PerMethodResult(unittest.TestResult):
    """Collects per-method status & wall duration while sharing one setUpClass/tearDownClass."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, Any]] = []
        self._starts: dict[str, float] = {}

    def startTest(self, test: unittest.TestCase) -> None:
        super().startTest(test)
        self._starts[test.id()] = time.monotonic()

    def _elapsed(self, test: unittest.TestCase) -> float:
        t0 = self._starts.pop(test.id(), None)
        return round(time.monotonic() - t0, 3) if t0 is not None else 0.0

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self.records.append({"id": test.id(), "status": "OK", "elapsed_s": self._elapsed(test), "detail": ""})

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        tb = self._exc_info_to_string(err, test)
        self.records.append({"id": test.id(), "status": "FAIL", "elapsed_s": self._elapsed(test), "detail": tb})

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        tb = self._exc_info_to_string(err, test)
        self.records.append({"id": test.id(), "status": "ERROR", "elapsed_s": self._elapsed(test), "detail": tb})

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self.records.append({"id": test.id(), "status": "SKIP", "elapsed_s": self._elapsed(test), "detail": reason})


def _run_test_unit(test_ids: list[str]) -> list[dict[str, Any]]:
    if str(_SKILL_ROOT) not in sys.path:
        sys.path.insert(0, str(_SKILL_ROOT))
    t0 = time.monotonic()
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for tid in test_ids:
        try:
            suite.addTests(loader.loadTestsFromName(tid))
        except Exception as exc:
            return [{
                "id": tid,
                "status": "ERROR",
                "elapsed_s": round(time.monotonic() - t0, 3),
                "detail": f"Load error for {tid}: {exc!r}",
            }]

    res = _PerMethodResult()
    captured = ""
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    try:
        with tempfile.TemporaryFile(mode="w+b") as cap_f:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(cap_f.fileno(), 1)
            os.dup2(cap_f.fileno(), 2)
            try:
                suite.run(res)
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(saved_out, 1)
                os.dup2(saved_err, 2)
            cap_f.seek(0)
            captured = cap_f.read().decode("utf-8", errors="replace").strip()
    finally:
        os.close(saved_out)
        os.close(saved_err)

    total_dt = round(time.monotonic() - t0, 3)
    records = list(res.records)
    # Catch setUpClass/tearDownClass errors (reported via unittest _ErrorHolder not present in startTest).
    recorded_ids = {r["id"] for r in records}
    if not records and res.errors:
        tb = "\n".join(err_tb for _, err_tb in res.errors)
        if captured:
            tb = f"{tb.rstrip()}\n--- captured stdout/stderr ---\n{captured}"
        return [{"id": tid, "status": "ERROR", "elapsed_s": total_dt if i == 0 else 0.0, "detail": tb} for i, tid in enumerate(test_ids)]

    for r in records:
        if r["status"] in ("FAIL", "ERROR") and captured:
            r["detail"] = f"{r['detail'].rstrip()}\n--- captured stdout/stderr ---\n{captured}"
    for tid in test_ids:
        if tid not in recorded_ids:
            detail = "\n".join(err_tb for _, err_tb in res.errors) if res.errors else "Test did not report a result (possible setUpClass skip/error)"
            if captured:
                detail = f"{detail.rstrip()}\n--- captured stdout/stderr ---\n{captured}"
            status = "SKIP" if (res.skipped and not res.errors) else "ERROR"
            records.append({"id": tid, "status": status, "elapsed_s": 0.0, "detail": detail})
    # Attribute setUpClass overhead to the first method in single-method units so timings match wall time.
    if len(records) == 1 and records[0]["elapsed_s"] < total_dt:
        records[0]["elapsed_s"] = total_dt
    return records


def _run_pool(
    units: list[dict[str, Any]],
    *,
    workers: int,
    queue_name: str,
    fail_fast: bool,
    quiet: bool,
    t_start: float,
    on_records: Any,
) -> bool:
    """Execute scheduled units in a ProcessPoolExecutor; returns True if aborted early via fail-fast."""
    aborted = False
    active_file = Path(tempfile.gettempdir()) / f"gpu_triage_rt_{queue_name}_{os.getpid()}.txt"
    _write_active_workers(active_file, workers)
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_parallel_worker,
            initargs=(str(active_file),),
        ) as ex:
            queue_iter = iter(units)
            fut_map: dict[concurrent.futures.Future[list[dict[str, Any]]], dict[str, Any]] = {}
            for _ in range(min(workers, len(units))):
                u = next(queue_iter, None)
                if u is None:
                    break
                fut_map[ex.submit(_run_test_unit, u["test_ids"])] = u
            pending = set(fut_map.keys())
            done_tests = 0
            total_tests = sum(len(u["test_ids"]) for u in units)
            last_hb = time.monotonic()
            while pending:
                done_set, pending = concurrent.futures.wait(
                    pending,
                    timeout=10.0,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done_set:
                    if fut.cancelled():
                        continue
                    recs = fut.result()
                    done_tests += len(recs)
                    on_records(recs)
                    if fail_fast and any(r["status"] in ("FAIL", "ERROR") for r in recs):
                        aborted = True
                        for pfut in pending:
                            if not pfut.done():
                                pfut.cancel()
                        pending.clear()
                        break
                if not aborted:
                    while len(pending) < workers:
                        nxt = next(queue_iter, None)
                        if nxt is None:
                            break
                        nfut = ex.submit(_run_test_unit, nxt["test_ids"])
                        fut_map[nfut] = nxt
                        pending.add(nfut)
                _write_active_workers(active_file, len(pending) if pending else 1)
                now = time.monotonic()
                if pending and (now - last_hb >= 10.0):
                    active_names = [fut_map[f]["label"] for f in pending]
                    preview = ", ".join(active_names[:3])
                    if len(active_names) > 3:
                        preview += f", +{len(active_names) - 3}"
                    print(
                        f"  [PROG ] {queue_name} {done_tests}/{total_tests} done ({now - t_start:.1f}s) | running={len(active_names)} [{preview}]",
                        flush=True,
                    )
                    last_hb = now
            if quiet and total_tests > 0:
                print(
                    f"  [DONE ] {queue_name} {done_tests}/{total_tests} finished ({time.monotonic() - t_start:.1f}s)",
                    flush=True,
                )
    finally:
        try:
            active_file.unlink(missing_ok=True)
        except OSError:
            pass
    return aborted


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tiered, class-fixture-aware LPT unittest runner for gpu-profile-triage.")
    ap.add_argument("targets", nargs="*", help="Group name or dotted unittest module/class/method (default: all).")
    ap.add_argument("-t", "--tier", dest="tiers", nargs="+", action="extend", default=[], choices=TIER_CHOICES, help=f"Execution tier(s): {', '.join(TIER_CHOICES)} (default: all).")
    ap.add_argument("--list-tiers", action="store_true", help="List execution tiers, test counts, and cached CPU times.")
    ap.add_argument("-p", "--platform", dest="platforms", nargs="+", action="extend", default=[], choices=PLATFORM_CHOICES, help=f"Platform filter(s): {', '.join(PLATFORM_CHOICES)} (default: auto = probe host capabilities).")
    ap.add_argument("--list-platforms", action="store_true", help="Probe host capabilities and list platform x tier runnable counts.")
    ap.add_argument("--strict-platform", action="store_true", help="Fail-closed: disable automatic exclusion of tests whose host capabilities are missing.")
    ap.add_argument("-g", "--group", dest="groups", nargs="+", action="extend", default=[], help=f"Test group(s): {', '.join(TEST_GROUPS)}.")
    ap.add_argument("--list-groups", action="store_true", help="List available test groups, modules, and test counts.")
    ap.add_argument("--codegen", "--include-codegen", dest="include_codegen", action="store_true", help="Include `scripts/tests/codegen/*` tests (excluded from default runs unless requested explicitly via `--codegen`, `-g codegen*`, or a codegen target).")
    ap.add_argument("--include-live", action="store_true", help="Include `gpu`/`e2e` live tests inside `--group codegen`.")
    ap.add_argument("--fast", "--no-live", dest="fast_only", action="store_true", help="Shorthand for `--tier unit static` (skip live GPU0 and E2E tests).")
    ap.add_argument("-x", "--fail-fast", dest="fail_fast", action="store_true", help="Stop immediately on the first FAIL or ERROR.")
    ap.add_argument("--always-run-serial", action="store_true", help="Still run live/serial GPU0 queues even if offline parallel tests failed.")
    ap.add_argument("-j", "--jobs", type=int, default=min(10, max(1, os.cpu_count() or 1)), help="Parallel CPU worker count.")
    ap.add_argument("-k", "--filter", dest="patterns", action="append", default=[], help="Substring filter (repeatable, OR).")
    ap.add_argument("--no-serial-split", action="store_true", help="Run all tests in parallel CPU queue (unsafe for GPU0 tests).")
    ap.add_argument("--no-class-grouping", action="store_true", help="Disable automatic setUpClass/tearDownClass class-fixture grouping.")
    ap.add_argument("-q", "--quiet", action="store_true", help="Only print failures, summary, and slowest tests.")
    ap.add_argument("--top-slow", type=int, default=5, help="Print top N slowest tests (default: 5).")
    args = ap.parse_args(argv)

    os.chdir(_SKILL_ROOT)
    timings = _load_timings()
    host_caps = probe_host_capabilities()

    if args.list_platforms:
        all_metas, lstats = _discover_tests(
            args.targets,
            args.groups,
            args.patterns,
            allowed_tiers=set(EXEC_TIERS),
            include_live=True,
            include_codegen=args.include_codegen,
        )
        rep = platform_matrix_report(all_metas, host_caps, EXEC_TIERS)
        print(f"Host capabilities: {format_host_caps_summary(host_caps)}")
        present_caps = [k for k, v in host_caps.items() if v]
        missing_caps = [k for k, v in host_caps.items() if not v]
        print(f"  PRESENT ({len(present_caps)}): {', '.join(present_caps) or 'none'}")
        print(f"  MISSING ({len(missing_caps)}): {', '.join(missing_caps) or 'none'}")
        print("Platform x Tier matrix (runnable/total on this host):")
        for p in PLATFORMS:
            ent = rep["platforms"][p]
            t_str = ", ".join(f"{t}={ent['tiers'][t]['runnable']}/{ent['tiers'][t]['total']}" for t in EXEC_TIERS)
            miss_str = ""
            if ent["missing_cap_hits"]:
                top_m = ", ".join(f"{k}({v})" for k, v in list(ent["missing_cap_hits"].items())[:4])
                miss_str = f" | missing: {top_m}"
            print(f"  {p:8s} ({ent['runnable']:3d}/{ent['total']:3d} runnable) [{t_str}]{miss_str}")
        ex_cg = int(lstats.get("excluded_codegen", 0))
        cg_note = f" | excluded_codegen={ex_cg} (pass `--codegen` to include)" if ex_cg else ""
        print(f"  TOTAL    ({rep['runnable']:3d}/{rep['total']:3d} runnable){cg_note}")
        return 0

    if args.list_tiers:
        all_metas, lstats = _discover_tests(
            args.targets,
            args.groups,
            args.patterns,
            allowed_tiers=set(EXEC_TIERS),
            include_live=True,
            include_codegen=args.include_codegen,
        )
        tier_notes = {
            "unit": "pure CPU Python/TOML/ABI/config/math/mock (0 nvcc/faial/GPU)",
            "static": "offline ptxas-matrix/faial/hygiene/audit/single-op codegen (0 GPU0)",
            "gpu": "focused live RTX/CUDA parity + 4x compute-sanitizer (bounded gpu-live pool)",
            "e2e": "heavy multi-rung bundle/CMake/fatbin/autotune/nsys/ncu/Docker-pool E2E",
        }
        tot_n = 0
        tot_run = 0
        for tname in EXEC_TIERS:
            t_metas = [m for m in all_metas if m["tier"] == tname]
            t_run = [m for m in t_metas if not missing_capabilities(m["requires"], host_caps)]
            t_units = _build_units(t_metas, timings, group_class_fixtures=not args.no_class_grouping)
            est_cpu = sum(float(u["est_s"]) for u in t_units)
            tot_n += len(t_metas)
            tot_run += len(t_run)
            print(f"  {tname:8s} ({len(t_run):3d}/{len(t_metas):3d} runnable in {len(t_units):3d} units, ~{est_cpu:6.0f}s est CPU): {tier_notes[tname]}")
        ex_cg = int(lstats.get("excluded_codegen", 0))
        cg_note = f" | excluded_codegen={ex_cg} (pass `--codegen` to include)" if ex_cg else ""
        print(f"  TOTAL    ({tot_run:3d}/{tot_n:3d} runnable){cg_note}")
        return 0

    if args.list_groups:
        total = 0
        for grp in ("audit", "codegen", "codegen-live", "faial", "hygiene", "kb", "triage"):
            g_cases, _ = _discover_group_cases(grp, include_live=False)
            total += len(g_cases)
            if grp == "codegen-live":
                note = "opt-in live GPU0 / heavy E2E codegen tests (run via `--codegen --tier gpu|e2e` or `--group codegen-live`)"
            else:
                mods = sorted(p.stem for p in (_TESTS_ROOT / grp).glob("test_*.py"))
                note = ", ".join(mods) + (" [opt-in via `--codegen` or `-g codegen`, offline parallel]" if grp == "codegen" else "")
            print(f"  {grp:12s} ({len(g_cases):3d} tests): {note}")
        print(f"  TOTAL        ({total:3d} tests)")
        return 0

    allowed_tiers = _resolve_tiers(args.tiers, fast_only=args.fast_only)
    allowed_platforms, auto_cap_filter = resolve_platform_filter(args.platforms)
    effective_cap_filter = auto_cap_filter and (not args.strict_platform)
    metas, disc_stats = _discover_tests(
        args.targets,
        args.groups,
        args.patterns,
        allowed_tiers=allowed_tiers,
        allowed_platforms=allowed_platforms,
        host_caps=host_caps,
        filter_by_caps=effective_cap_filter,
        include_live=args.include_live or bool(args.tiers),
        include_codegen=args.include_codegen,
    )
    excluded_codegen = int(disc_stats["excluded_codegen"])
    excluded_live = int(disc_stats["excluded_live"])
    excluded_platform = int(disc_stats["excluded_platform"])
    excluded_unsupported = int(disc_stats["excluded_unsupported"])
    missing_cap_counts: dict[str, int] = disc_stats["missing_cap_counts"]
    if not metas:
        if excluded_unsupported > 0 and effective_cap_filter:
            miss_s = ", ".join(f"{k}({v})" for k, v in list(missing_cap_counts.items())[:6])
            print(
                f"[run_tests] 0 runnable tests on this host (excluded_unsupported={excluded_unsupported} "
                f"[missing: {miss_s}]; pass `--strict-platform` or `--platform all` to force).",
                flush=True,
            )
            return 0
        print("NO TESTS MATCHED", file=sys.stderr)
        return 5

    group_fixtures = not args.no_class_grouping
    if args.no_serial_split:
        par_metas, gpu_metas, ser_metas = list(metas), [], []
    else:
        # Keep methods of the same class-fixture in the strongest required queue so setUpClass never splits!
        cls_queue: dict[str, str] = {}
        rank = {"parallel": 0, "gpu": 1, "serial": 2}
        for m in metas:
            q = "serial" if m["exclusive_serial"] else ("gpu" if _is_live_tier(m["tier"]) else "parallel")
            if group_fixtures and m["has_class_fixture"]:
                cid = str(m["class_id"])
                prev = cls_queue.get(cid, "parallel")
                cls_queue[cid] = q if rank[q] > rank[prev] else prev
        par_metas, gpu_metas, ser_metas = [], [], []
        for m in metas:
            if group_fixtures and m["has_class_fixture"]:
                q = cls_queue[str(m["class_id"])]
            else:
                q = "serial" if m["exclusive_serial"] else ("gpu" if _is_live_tier(m["tier"]) else "parallel")
            if q == "serial":
                ser_metas.append(m)
            elif q == "gpu":
                gpu_metas.append(m)
            else:
                par_metas.append(m)

    par_units = _build_units(par_metas, timings, group_class_fixtures=group_fixtures)
    gpu_units = _build_units(gpu_metas, timings, group_class_fixtures=group_fixtures)
    ser_units = _build_units(ser_metas, timings, group_class_fixtures=group_fixtures)

    jobs = max(1, min(args.jobs, len(par_units) or 1))
    gpu_jobs = max(1, min(2, args.jobs, len(gpu_units) or 1))
    cpus = os.cpu_count() or 4
    explicit_inner = os.environ.get("GPU_TRIAGE_JOBS", "").strip()
    inner_note = (
        f"{int(explicit_inner)}t"
        if explicit_inner.isdigit() and int(explicit_inner) > 0
        else f"dyn({max(1, cpus // jobs)}..{min(12, cpus)}t)"
    )
    tier_counts = ", ".join(f"{t}={sum(1 for m in metas if m['tier'] == t)}" for t in EXEC_TIERS if any(m["tier"] == t for m in metas))
    plat_counts = ", ".join(f"{p}={sum(1 for m in metas if m['platform'] == p)}" for p in PLATFORMS if any(m["platform"] == p for m in metas))
    ex_parts: list[str] = []
    if excluded_codegen > 0:
        ex_parts.append(f"excluded_codegen={excluded_codegen}")
    if excluded_live > 0:
        ex_parts.append(f"excluded_live={excluded_live}")
    if excluded_platform > 0:
        ex_parts.append(f"excluded_platform={excluded_platform}")
    if excluded_unsupported > 0:
        top_m = ", ".join(f"{k}({v})" for k, v in list(missing_cap_counts.items())[:5])
        ex_parts.append(f"excluded_unsupported={excluded_unsupported} [missing: {top_m}]")
    ex_note = (" | " + " | ".join(ex_parts)) if ex_parts else ""
    gpu_note = f", gpu-live={len(gpu_metas)}t/{len(gpu_units)}u @ {gpu_jobs}w" if gpu_units else ""
    ser_note = f", serial={len(ser_metas)}t/{len(ser_units)}u" if ser_units else ""
    plat_label = ",".join(args.platforms) if args.platforms else "auto"
    print(f"[run_tests] platform={plat_label} | host_caps: {format_host_caps_summary(host_caps)}", flush=True)
    print(
        f"[run_tests] discovered={len(metas)} [{tier_counts}] ({plat_counts}) "
        f"(parallel={len(par_metas)}t/{len(par_units)}u @ {jobs}w x {inner_note} [LPT]{gpu_note}{ser_note}){ex_note}",
        flush=True,
    )

    t_start = time.monotonic()
    results: list[dict[str, Any]] = []
    aborted_early = False

    def _record_many(recs: list[dict[str, Any]]) -> None:
        for rec in recs:
            results.append(rec)
            if not args.quiet or rec["status"] in ("FAIL", "ERROR"):
                short = rec["id"].split(".")[-1]
                print(f"  [{rec['status']:5s}] {rec['elapsed_s']:6.2f}s  {short}", flush=True)

    if par_units:
        aborted_early = _run_pool(
            par_units,
            workers=jobs,
            queue_name="parallel",
            fail_fast=args.fail_fast,
            quiet=args.quiet,
            t_start=t_start,
            on_records=_record_many,
        )

    parallel_bad = any(r["status"] in ("FAIL", "ERROR") for r in results)
    skipped_serial_count = 0
    if gpu_units or ser_units:
        if (parallel_bad and not args.always_run_serial) or aborted_early:
            skipped_serial_count = len(gpu_metas) + len(ser_metas)
            print(
                f"[run_tests] skipping {skipped_serial_count} live/serial GPU0 test(s) because parallel phase already failed "
                "(pass `--always-run-serial` to force).",
                flush=True,
            )
        else:
            if gpu_units:
                aborted_early = _run_pool(
                    gpu_units,
                    workers=gpu_jobs,
                    queue_name="gpu-live",
                    fail_fast=args.fail_fast,
                    quiet=args.quiet,
                    t_start=t_start,
                    on_records=_record_many,
                )
            if aborted_early:
                skipped_serial_count = len(ser_metas)
            else:
                for s_idx, u in enumerate(ser_units, 1):
                    print(f"  [RUN  ] serial {s_idx}/{len(ser_units)}: {u['label']} ...", flush=True)
                    recs = _run_test_unit(u["test_ids"])
                    _record_many(recs)
                    if args.fail_fast and any(r["status"] in ("FAIL", "ERROR") for r in recs):
                        aborted_early = True
                        skipped_serial_count = sum(len(rem["test_ids"]) for rem in ser_units[s_idx:])
                        break

    _save_timings(timings, results)

    total_s = time.monotonic() - t_start
    passed = sum(1 for r in results if r["status"] == "OK")
    skipped = sum(1 for r in results if r["status"] == "SKIP")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    errors = sum(1 for r in results if r["status"] == "ERROR")

    bad = [r for r in results if r["status"] in ("FAIL", "ERROR")]
    for r in bad:
        print(f"\n{'=' * 72}\n{r['status']}: {r['id']} ({r['elapsed_s']:.2f}s)\n{'-' * 72}\n{r['detail'].rstrip()}")

    if args.top_slow > 0 and results:
        slowest = sorted(results, key=lambda r: -r["elapsed_s"])[: args.top_slow]
        print("\nTop slowest tests:")
        for r in slowest:
            print(f"  {r['elapsed_s']:6.2f}s  {r['id']}")

    extra_tail = f", skipped_serial={skipped_serial_count}" if skipped_serial_count else ""
    print(
        f"\nSummary: Passed={passed} / Skipped={skipped} / Failed={failed} / Errors={errors} "
        f"(ran={len(results)}/{len(metas)}{extra_tail} in {total_s:.2f}s wall)",
        flush=True,
    )
    return 0 if (failed == 0 and errors == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())

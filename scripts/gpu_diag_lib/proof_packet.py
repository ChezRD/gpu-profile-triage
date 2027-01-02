"""Workload proof packet builder & fail-closed completeness gate (`proof-packet`)."""
from __future__ import annotations

import datetime as _dt
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .common import run_cmd
from .parsing import build_kernel_lookup, match_kernel_lookup, normalize_kernel_sig
from .ptxas_tool import _demangle_symbols

SCHEMA_VERSION = "gpu_triage_proof_packet_v1"
_SENTINELS = frozenset({
    "", "__fill__", "__todo__", "todo", "tbd", "unknown", "n/a", "na", "none", "null", "todo_fill",
})


def _collect_git_provenance(cwd: Path | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"repo_root": None, "commit_sha": "unknown", "branch": "unknown", "dirty": True}
    try:
        r_root = run_cmd(["git", "rev-parse", "--show-toplevel"], cwd=cwd, timeout=5)
        if r_root.returncode == 0:
            out["repo_root"] = r_root.stdout.strip()
        r_sha = run_cmd(["git", "rev-parse", "HEAD"], cwd=cwd, timeout=5)
        if r_sha.returncode == 0:
            out["commit_sha"] = r_sha.stdout.strip()
        r_br = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, timeout=5)
        if r_br.returncode == 0:
            out["branch"] = r_br.stdout.strip()
        r_st = run_cmd(["git", "status", "--porcelain"], cwd=cwd, timeout=5)
        if r_st.returncode == 0:
            out["dirty"] = bool(r_st.stdout.strip())
    except Exception:
        pass
    return out


def _collect_gpu_provenance() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False}
    try:
        res = run_cmd(
            [
                smi,
                "--query-gpu=name,driver_version,clocks.current.sm,clocks.max.sm,clocks.current.memory,persistence_mode,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=10,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 7:
                return {
                    "available": True,
                    "gpu_sku": parts[0],
                    "driver_version": parts[1],
                    "sm_clock_mhz": parts[2],
                    "sm_clock_max_mhz": parts[3],
                    "mem_clock_mhz": parts[4],
                    "persistence_mode": parts[5],
                    "vram_mib": parts[6],
                }
    except Exception:
        pass
    return {"available": False}


def _load_opt(path: Path | None, expected_kinds: tuple[str, ...] | None = None) -> dict[str, Any] | None:
    if path is None:
        return None
    if not path.is_file():
        raise RuntimeError(f"Proof packet input not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"Proof packet input must be a JSON object: {path}")
    if expected_kinds is not None:
        got = data.get("kind")
        if got not in expected_kinds:
            raise RuntimeError(f"Proof packet input {path} has kind={got!r}, expected one of {expected_kinds}")
    return data


def _strip_outer_ns(name: str) -> str:
    s = name.strip()
    lt = s.find("<")
    if lt >= 0:
        return s[:lt].split("::")[-1].strip() + s[lt:]
    return s.split("::")[-1].strip()


def _base_kname(name: str) -> str:
    return name.split("<", 1)[0].split("::")[-1].strip()


def _norm_k(name: str) -> str:
    s = _strip_outer_ns(name)
    s = re.sub(r"\((?:unsigned\s+)?(?:char|short|int|long(?:\s+long)?|bool)\)\s*", "", s)
    s = re.sub(r"(?<=\d)[uUlL]+(?=\s*[,>\)])", "", s)
    s = re.sub(r"\btrue\b", "1", s)
    s = re.sub(r"\bfalse\b", "0", s)
    return re.sub(r"\s+", "", s)


def build_proof_packet(
    *,
    workload: str,
    claim: str,
    nsys_path: Path | None = None,
    ncu_path: Path | None = None,
    headroom_path: Path | None = None,
    audit_path: Path | None = None,
    faial_path: Path | None = None,
    sanitize_path: Path | None = None,
    ptxas_path: Path | None = None,
    sass_verify_path: Path | None = None,
    xe_sync_path: Path | None = None,
    diff_path: Path | None = None,
    coverage_path: Path | None = None,
    parity_passed: bool = False,
    parity_note: str = "",
    git_cwd: Path | None = None,
    git_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a self-verifying proof packet and auto-populate `proven` + `not_proven`."""
    git_info = dict(git_override) if git_override is not None else _collect_git_provenance(git_cwd)
    gpu_info = _collect_gpu_provenance()

    ns = _load_opt(nsys_path, ("nsys", "xe_trace"))
    nc = _load_opt(ncu_path, ("ncu", "xe_hotspots", "xe_gtpin"))
    hr = _load_opt(headroom_path, ("headroom",))
    au = _load_opt(audit_path, ("audit", "xe_audit", "intel_cpu_audit"))
    fa = _load_opt(faial_path, ("faial", "xe_faial"))
    sa = _load_opt(sanitize_path, ("sanitize", "xe_sanitize"))
    pm = _load_opt(ptxas_path, ("ptxas_matrix", "xe_ocloc_matrix", "intel_cpu_matrix"))
    sv = _load_opt(sass_verify_path, ("sass_verify", "xe_isa_verify", "intel_cpu_isa_verify"))
    sy = _load_opt(xe_sync_path, ("xe_sync_check",))
    df = _load_opt(diff_path, ("diff", "nsys_diff", "ncu_diff", "diff_matrix"))
    cv = _load_opt(coverage_path, ("coverage",))

    gates: list[dict[str, Any]] = []
    proven: list[str] = []
    not_proven: list[str] = []

    def _add_gate(name: str, passed: bool, required: bool, ev_path: Path | None, detail: str, np_reason: str | None = None) -> None:
        gates.append({
            "name": name,
            "passed": bool(passed),
            "required_for_verdict": bool(required),
            "evidence_path": str(ev_path) if ev_path is not None else None,
            "detail": detail,
        })
        if passed:
            proven.append(f"{name}: {detail}")
        elif required:
            not_proven.append(np_reason or f"{name}: {detail}")

    # 1. Git cleanliness
    is_clean = git_info.get("dirty") is False
    _add_gate(
        "clean_git_tree",
        is_clean,
        True,
        None,
        f"commit={str(git_info.get('commit_sha', 'unknown'))[:12]} dirty={git_info.get('dirty')}",
        "clean_git_tree: working tree has uncommitted changes",
    )

    # 2. NSYS timeline & GPU autonomy + unimodal/CV capture check
    if ns is not None:
        aut = ns.get("gpu_autonomy")
        aut_ok = isinstance(aut, dict) and bool(aut.get("autonomous_pass", False))
        cap = ns.get("capture") or {}
        bimodal = bool(cap.get("bimodal") or cap.get("bimodal_detected"))
        cv_failed = cap.get("cv_gate_passed") is False
        s = ns.get("summary") or {}
        extra_bits: list[str] = []
        if s.get("cupti_graph_while_overhead_ms") and float(s["cupti_graph_while_overhead_ms"]) > 0.0:
            extra_bits.append(
                f"eff_idle_pct={s.get('effective_gpu_idle_pct')}% (cupti_while_overhead={s.get('cupti_graph_while_overhead_ms')}ms)"
            )
        if s.get("graph_trace_mode") == "graph":
            extra_bits.append("graph_trace_mode=graph")
        extra_s = (" " + " ".join(extra_bits)) if extra_bits else ""
        _add_gate(
            "nsys_gpu_autonomy",
            aut_ok and not bimodal and not cv_failed,
            True,
            nsys_path,
            f"window_ms={s.get('window_ms')} idle_pct={s.get('gpu_idle_pct')}%{extra_s} autonomous_pass={aut_ok} bimodal={bimodal} cv_ok={not cv_failed}",
            "nsys_gpu_autonomy: GPU autonomy violations, missing gpu_autonomy block, bimodal regime, or CV gate failure",
        )
    else:
        _add_gate("nsys_gpu_autonomy", False, True, None, "missing --nsys report", "nsys_gpu_autonomy: no NSYS timeline report attached")

    # 3. NCU micro-arch & coverage >= 60%
    if nc is not None:
        nc_kcnt = int(nc.get("kernel_count") or len(nc.get("kernels") or []))
        if hr is not None and hr.get("mode") != "ncu_only":
            cov_pct = hr.get("ncu_coverage_pct")
            cov_ok = bool(hr.get("ncu_coverage_sufficient", False))
            if cov_pct is not None and float(cov_pct) < 60.0:
                cov_ok = False
        elif ns is not None and (ns.get("kernels") or []):
            ns_ks = ns.get("kernels") or []
            ns_tot_ms = sum(float(k.get("total_ms") or 0.0) for k in ns_ks)
            nc_lookup = build_kernel_lookup(nc.get("kernels") or [], lambda ck: ck.get("short_name") or "")
            matched_ms = sum(
                float(sk.get("total_ms") or 0.0)
                for sk in ns_ks
                if match_kernel_lookup(str(sk.get("short_name") or ""), nc_lookup) is not None
            )
            cov_pct = round(100.0 * matched_ms / ns_tot_ms, 2) if ns_tot_ms > 0.0 else 0.0
            cov_ok = cov_pct >= 60.0
        else:
            cov_pct = None
            cov_ok = False
        _add_gate(
            "ncu_microarch_coverage",
            cov_ok and nc_kcnt > 0,
            True,
            ncu_path,
            f"kernels={nc_kcnt} ncu_cov_pct={cov_pct}",
            (
                "ncu_microarch_coverage: cannot verify >=60% NCU coverage without --headroom or --nsys kernels"
                if cov_pct is None
                else f"ncu_microarch_coverage: NCU coverage insufficient ({cov_pct}% < 60%)"
            ),
        )
    else:
        _add_gate("ncu_microarch_coverage", False, True, None, "missing --ncu report", "ncu_microarch_coverage: no NCU hardware counter report attached")

    # 4. Pure-INT & 0-spill audit (also blocks unannotated SMEM byte-wide LDS.S8/STS.U8 warnings & cross-ctx hazards)
    if au is not None:
        sm = au.get("summary") or {}
        smem_bw_cnt = int(sm.get("smem_byte_wide_warning_count") or len(au.get("smem_byte_wide_warnings") or []))
        cross_ctx_high_cnt = int(
            sm.get("cross_ctx_high_error_count")
            or sum(1 for h in (au.get("cross_ctx_hazards") or []) if str(h.get("severity") or "").upper() == "HIGH")
        )
        if au.get("kind") in ("xe_audit", "intel_cpu_audit"):
            au_ok = bool(au.get("passed"))
            _add_gate(
                "pure_int_zero_spill_audit",
                au_ok,
                True,
                audit_path,
                f"kind={au.get('kind')} passed={au_ok} spills={len(au.get('spills') or [])}",
                f"pure_int_zero_spill_audit: {au.get('kind')} failed",
            )
        else:
            au_ok = bool(au.get("pure_int_gate_passed")) and smem_bw_cnt == 0 and cross_ctx_high_cnt == 0
            _add_gate(
                "pure_int_zero_spill_audit",
                au_ok,
                True,
                audit_path,
                f"spills={sm.get('binary_spill_count', 0)} fp_errs={sm.get('fp_materialization_error_count', 0)} bans={sm.get('ban_hit_count', 0)} smem_bw={smem_bw_cnt} cross_ctx_high={cross_ctx_high_cnt}",
                (
                    f"pure_int_zero_spill_audit: {cross_ctx_high_cnt} HIGH cross-context/cross-stream shared mutable state hazard(s)"
                    if cross_ctx_high_cnt > 0
                    else (
                        f"pure_int_zero_spill_audit: {smem_bw_cnt} unresolved SMEM byte-wide access warning(s)"
                        if (bool(au.get("pure_int_gate_passed")) and smem_bw_cnt > 0)
                        else "pure_int_zero_spill_audit: audit --strict-int failed"
                    )
                ),
            )
    else:
        _add_gate("pure_int_zero_spill_audit", False, True, None, "missing --audit report", "pure_int_zero_spill_audit: no audit --strict-int report attached")

    # 4b. Hot HIGH-severity SASS SFU/MUFU offload audit (prevents silently ignoring hot MUFU/VQ_MUFU bottlenecks)
    if au is not None and ns is not None:
        mufu_ws = au.get("mufu_offload_warnings") or []

        def _is_high_mufu_w(w: dict[str, Any]) -> bool:
            if w.get("severity") in ("HIGH", "MEDIUM"):
                return w["severity"] == "HIGH"
            bd = w.get("mufu_breakdown") or {}
            ex2 = int(bd.get("EX2") or 0)
            rcp = int(bd.get("RCP") or 0)
            rsq = int(bd.get("RSQ") or 0)
            lg2 = int(bd.get("LG2") or 0)
            trig = int(bd.get("TRIG") or 0)
            offloadable = ex2 + rcp + rsq + lg2 + trig
            ops = int(w.get("mufu_ops") or 0)
            sh = float(w.get("mufu_share_pct") or 0.0)
            f2i = int(w.get("scalar_f2i_i2f_ops") or 0)
            if offloadable == 0 and f2i == 0:
                return False
            return (ex2 > 0 and rcp > 0) or (ex2 + rcp + rsq >= 8) or (offloadable >= 8 and sh >= 15.0) or (ops >= 4 and f2i >= 32)

        raw_mangled = [str(w.get("symbol") or "") for w in mufu_ws if not w.get("display_name") and str(w.get("symbol") or "").startswith("_Z")]
        dmap = _demangle_symbols(raw_mangled) if raw_mangled else {}

        # Build hot NSYS lookup (>=1.0 ms); preserve namespaces to prevent cross-rung/cross-namespace collisions
        ns_hot_by_sn: dict[str, tuple[str, float]] = {}
        ns_base: dict[str, tuple[str, float]] = {}
        ns_base_counts: dict[str, int] = {}
        for nk in ns.get("kernels") or []:
            sn = str(nk.get("short_name") or "").strip()
            tms = float(nk.get("total_ms") or 0.0)
            if not sn or tms < 1.0:
                continue
            if sn not in ns_hot_by_sn or tms > ns_hot_by_sn[sn][1]:
                ns_hot_by_sn[sn] = (sn, tms)
            bn = sn.split("<", 1)[0].split("::")[-1].strip()
            if bn:
                ns_base_counts[bn] = ns_base_counts.get(bn, 0) + 1
                if bn not in ns_base or tms > ns_base[bn][1]:
                    ns_base[bn] = (sn, tms)
        ns_lookup = build_kernel_lookup(list(ns_hot_by_sn.values()), lambda e: e[0])

        # Build NCU DRAM-saturation proof lookup (dram_pct >= 80% AND MEASURED xu_pipe_pct < 10%)
        ncu_dram_entries: list[str] = []
        ncu_dram_proved_base: dict[str, str] = {}
        ncu_base_counts: dict[str, int] = {}
        if nc is not None:
            for ck in nc.get("kernels") or []:
                sn = str(ck.get("short_name") or "").strip()
                bn_c = sn.split("<", 1)[0].split("::")[-1].strip()
                if bn_c:
                    ncu_base_counts[bn_c] = ncu_base_counts.get(bn_c, 0) + 1
            for ck in nc.get("kernels") or []:
                sn = str(ck.get("short_name") or "").strip()
                hl = ck.get("headline") or {}
                dp = hl.get("dram_pct")
                xu = hl.get("xu_pipe_pct")
                if dp is not None and float(dp) >= 80.0 and xu is not None and float(xu) < 10.0:
                    ncu_dram_entries.append(sn)
                    bn_c = sn.split("<", 1)[0].split("::")[-1].strip()
                    if bn_c and ncu_base_counts.get(bn_c) == 1:
                        ncu_dram_proved_base[bn_c] = sn
        ncu_dram_lookup = build_kernel_lookup(ncu_dram_entries, lambda s: s)

        def _ns_compatible(a_name: str, b_name: str) -> bool:
            a_h = normalize_kernel_sig(a_name, strip_ns="none").split("<", 1)[0]
            b_h = normalize_kernel_sig(b_name, strip_ns="none").split("<", 1)[0]
            return ("::" not in a_h) or ("::" not in b_h) or a_h == b_h or a_h.endswith("::" + b_h) or b_h.endswith("::" + a_h)

        unproved_hot: dict[str, tuple[float, dict[str, Any]]] = {}
        for w in mufu_ws:
            if not _is_high_mufu_w(w):
                continue
            dn = str(w.get("display_name") or "").strip()
            if not dn or dn.startswith("_Z"):
                sym = str(w.get("symbol") or dn)
                dn = dmap.get(sym, sym)
            bn = _base_kname(dn)
            hit = match_kernel_lookup(dn, ns_lookup)
            if hit is None and ns_base_counts.get(bn) == 1:
                cand_h = ns_base[bn]
                if _ns_compatible(dn, cand_h[0]):
                    hit = cand_h
            if not hit:
                continue
            mkey, tms = hit
            proved_hit = match_kernel_lookup(mkey, ncu_dram_lookup)
            if (
                proved_hit is None
                and bn in ncu_dram_proved_base
                and ns_base_counts.get(bn) == 1
                and _ns_compatible(mkey, ncu_dram_proved_base[bn])
            ):
                proved_hit = ncu_dram_proved_base[bn]
            if proved_hit is not None:
                continue
            if mkey not in unproved_hot or tms > unproved_hot[mkey][0]:
                unproved_hot[mkey] = (tms, w)

        if unproved_hot:
            tot_ms = round(sum(v[0] for v in unproved_hot.values()), 2)
            sample = ", ".join(f"{k}({v[0]:.1f}ms)" for k, v in sorted(unproved_hot.items(), key=lambda kv: -kv[1][0])[:4])
            _add_gate(
                "sfu_mufu_offload_audit",
                False,
                True,
                audit_path,
                f"unproved_hot_high_mufu={len(unproved_hot)} ({tot_ms}ms): {sample}",
                f"sfu_mufu_offload_audit: {len(unproved_hot)} hot kernel(s) (>=1ms, {tot_ms}ms) have HIGH MUFU/SFU offload candidates ({sample}) without NCU DRAM>=80% & xu_pipe<10% proof",
            )
        else:
            _add_gate(
                "sfu_mufu_offload_audit",
                True,
                True,
                audit_path,
                f"unproved_hot_high_mufu=0 (total_mufu_warnings={len(mufu_ws)})",
            )
    else:
        _add_gate(
            "sfu_mufu_offload_audit",
            False,
            True,
            None,
            "missing --audit or --nsys report",
            "sfu_mufu_offload_audit: requires both --audit and --nsys reports",
        )

    # 5. Formal static Faial proof (fail-closed on BOTH DRF/parse failures AND proven cost warnings)
    if fa is not None:
        fa_cw = int(fa.get("cost_warning_count") or 0)
        fa_ok = bool(fa.get("passed")) and fa_cw == 0
        _add_gate(
            "faial_formal_drf",
            fa_ok,
            True,
            faial_path,
            f"mode={fa.get('mode')} kernels={len(fa.get('kernels_analyzed') or [])} failures={len(fa.get('failures') or [])} cost_warnings={fa_cw}",
            (
                f"faial_formal_drf: {fa_cw} proven cost warning(s) (`FAIAL_COST_BC_NONZERO`/`FAIAL_COST_UA_UNCOALESCED`) unresolved"
                if (bool(fa.get("passed")) and fa_cw > 0)
                else "faial_formal_drf: formal static analysis failed or had warnings"
            ),
        )
    else:
        _add_gate("faial_formal_drf", False, True, None, "missing --faial report", "faial_formal_drf: no faial formal proof attached")

    # 6. All-4 compute-sanitizer
    _REQ_SAN_TOOLS = {"memcheck", "initcheck", "racecheck", "synccheck"}
    if sa is not None:
        if sa.get("kind") == "xe_sanitize":
            err_n = int(sa.get("error_count") or 0)
            sa_ok = bool(sa.get("passed")) and err_n == 0
            _add_gate(
                "compute_sanitizer_4tool",
                sa_ok,
                True,
                sanitize_path,
                f"kind=xe_sanitize error_count={err_n} layers={sa.get('enabled_layers') or []}",
                "compute_sanitizer_4tool: xe-sanitize reported memory/race/barrier/API errors",
            )
        else:
            sa_tools = sa.get("tools") if isinstance(sa.get("tools"), dict) else {}
            missing_tools = sorted(_REQ_SAN_TOOLS - set(sa_tools.keys()))
            sa_ok = bool(sa.get("passed")) and not missing_tools
            _add_gate(
                "compute_sanitizer_4tool",
                sa_ok,
                True,
                sanitize_path,
                f"total_errors={sa.get('total_errors', 0)} tools={sorted(sa_tools.keys())}",
                (
                    f"compute_sanitizer_4tool: missing required sanitizer tool(s): {', '.join(missing_tools)}"
                    if (bool(sa.get("passed")) and missing_tools)
                    else "compute_sanitizer_4tool: compute-sanitizer reported errors or racecheck hazard warnings"
                ),
            )
    else:
        _add_gate("compute_sanitizer_4tool", False, True, None, "missing --sanitize report", "compute_sanitizer_4tool: no 4-tool compute-sanitizer proof attached")

    # 7. Multi-context / before-vs-after diff
    if df is not None:
        df_ok = bool(df.get("passed"))
        _add_gate(
            "diff_no_regression",
            df_ok,
            True,
            diff_path,
            f"passed={df_ok} kind={df.get('kind')}",
            "diff_no_regression: before-vs-after diff reported a regression or 0-overlap",
        )
    else:
        _add_gate("diff_no_regression", False, True, None, "missing --diff report", "diff_no_regression: no regression diff report attached")

    # 8. 100% manifest coverage gate (rejects silently omitted `--ncu` when `--ncu` is missing or flagged)
    if cv is not None:
        cv_sum = cv.get("summary") or {}
        cv_ncu_omitted = bool(cv_sum.get("ncu_omitted"))
        cv_ok = bool(cv.get("passed")) and not cv_ncu_omitted
        _add_gate(
            "triage_coverage_100pct",
            cv_ok,
            True,
            coverage_path,
            f"passed={cv_ok} errors={len(cv.get('errors') or [])} ncu_omitted={cv_ncu_omitted}",
            (
                "triage_coverage_100pct: coverage manifest omitted `--ncu` (`ncu_omitted=true`) — cannot certify without NCU"
                if cv_ncu_omitted
                else "triage_coverage_100pct: check-coverage did not pass 100%"
            ),
        )
    else:
        _add_gate("triage_coverage_100pct", False, True, None, "missing --coverage report", "triage_coverage_100pct: no check-coverage report attached")

    # 9. 2-turn / numerical parity attestation
    _add_gate(
        "numerical_and_2turn_parity",
        bool(parity_passed),
        True,
        None,
        parity_note or ("attested_passed" if parity_passed else "not_attested"),
        "numerical_and_2turn_parity: 2-turn / FP64 parity not attested (pass --parity-passed after running parity test)",
    )

    # Optional additional proofs (required_for_verdict=True ONLY when explicitly provided, so failing ones still block)
    if pm is not None:
        _add_gate(
            "ptxas_cross_rung",
            bool(pm.get("passed")),
            True,
            ptxas_path,
            f"rows={pm.get('row_count', 0)} failures={len(pm.get('failures') or [])}",
            "ptxas_cross_rung: cross-rung ptxas-matrix failed",
        )
    if sv is not None:
        _add_gate(
            "sass_verify",
            bool(sv.get("passed")),
            True,
            sass_verify_path,
            f"checks={len(sv.get('checks') or [])} failures={sv.get('failure_count', len(sv.get('failures') or []))}",
            "sass_verify: compiled ISA did not match expected optimization signatures",
        )
    if sy is not None:
        _add_gate(
            "xe_sync_check",
            bool(sy.get("passed")),
            True,
            xe_sync_path,
            f"kernels={len(sy.get('kernels_analyzed') or [])} wg_div={len(sy.get('cta_barrier_divergence') or [])} split_mismatch={len(sy.get('split_barrier_mismatches') or [])}",
            "xe_sync_check: OpenCL/SPIR-V barrier divergence or split-barrier mismatch detected",
        )

    all_required_passed = all(g["passed"] for g in gates if g["required_for_verdict"])
    status = "verdict" if (all_required_passed and not not_proven) else "draft"

    return {
        "kind": "proof_packet",
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "created_at_utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workload": workload.strip() or "unspecified",
        "claim": claim.strip() or "unspecified",
        "git": git_info,
        "gpu": gpu_info,
        "artifacts": {
            "nsys": str(nsys_path) if nsys_path else None,
            "ncu": str(ncu_path) if ncu_path else None,
            "headroom": str(headroom_path) if headroom_path else None,
            "audit": str(audit_path) if audit_path else None,
            "faial": str(faial_path) if faial_path else None,
            "sanitize": str(sanitize_path) if sanitize_path else None,
            "ptxas": str(ptxas_path) if ptxas_path else None,
            "sass_verify": str(sass_verify_path) if sass_verify_path else None,
            "diff": str(diff_path) if diff_path else None,
            "coverage": str(coverage_path) if coverage_path else None,
        },
        "gates": gates,
        "proven": proven,
        "not_proven": not_proven,
        "passed": status == "verdict",
    }


def validate_proof_packet(
    packet_path: Path,
    *,
    strict: bool = False,
    check_paths: bool = True,
) -> dict[str, Any]:
    """Validate an existing proof packet JSON for completeness, non-placeholder fields, and existing evidence files."""
    if not packet_path.is_file():
        return {"kind": "proof_packet_validate", "passed": False, "issues": [f"Packet not found: {packet_path}"]}
    try:
        data = json.loads(packet_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"kind": "proof_packet_validate", "passed": False, "issues": [f"Invalid JSON: {exc}"]}

    if not isinstance(data, dict):
        return {"kind": "proof_packet_validate", "packet": str(packet_path), "passed": False, "issue_count": 1, "issues": ["Packet JSON root must be an object"]}

    issues: list[str] = []
    if data.get("kind") != "proof_packet":
        issues.append(f"kind must be `proof_packet`, got `{data.get('kind')}`")
    if data.get("schema_version") != SCHEMA_VERSION:
        issues.append(f"schema_version must be `{SCHEMA_VERSION}`, got `{data.get('schema_version')}`")
    if data.get("status") not in ("draft", "verdict"):
        issues.append(f"status must be `draft` or `verdict`, got `{data.get('status')}`")
    for field in ("workload", "claim", "created_at_utc"):
        val = str(data.get(field) or "").strip().lower()
        if val in _SENTINELS or val == "unspecified":
            issues.append(f"missing or placeholder `{field}`")

    gates = data.get("gates")
    if not isinstance(gates, list) or not gates:
        issues.append("`gates` must be a non-empty list")
    else:
        for idx, g in enumerate(gates):
            if not isinstance(g, dict):
                issues.append(f"gates[{idx}] must be an object")
                continue
            ev = g.get("evidence_path")
            if check_paths and isinstance(ev, str) and ev.strip() and not Path(ev).exists():
                issues.append(f"gates[{idx}].evidence_path does not exist: {ev}")
            if (strict or data.get("status") == "verdict") and g.get("required_for_verdict") and not g.get("passed"):
                issues.append(f"required gate `{g.get('name')}` did not pass")

    if strict or data.get("status") == "verdict":
        if data.get("status") != "verdict":
            issues.append("--strict requires packet status == `verdict`")
        if data.get("passed") is not True:
            issues.append("verdict packet requires `passed == true`")
        git_d = data.get("git") if isinstance(data.get("git"), dict) else {}
        if git_d.get("dirty") is not False:
            issues.append("verdict packet requires clean git tree (`git.dirty == false`)")
        if str(git_d.get("commit_sha") or "").strip().lower() in _SENTINELS:
            issues.append("verdict packet requires a real `git.commit_sha` (not unknown/empty)")
        if data.get("not_proven"):
            issues.append(f"verdict packet still has {len(data['not_proven'])} unproven item(s): {data['not_proven'][:5]}")
        if isinstance(gates, list):
            by_name = {str(g.get("name") or ""): g for g in gates if isinstance(g, dict)}
            canonical_req = {
                "clean_git_tree",
                "nsys_gpu_autonomy",
                "ncu_microarch_coverage",
                "pure_int_zero_spill_audit",
                "sfu_mufu_offload_audit",
                "faial_formal_drf",
                "compute_sanitizer_4tool",
                "diff_no_regression",
                "triage_coverage_100pct",
                "numerical_and_2turn_parity",
            }
            missing_gates = sorted(canonical_req - set(by_name))
            if missing_gates:
                issues.append(f"verdict packet missing required canonical gate(s): {', '.join(missing_gates)}")
            artifact_backed_gates = canonical_req - {"clean_git_tree", "numerical_and_2turn_parity"}
            for cname in sorted(canonical_req & set(by_name)):
                cg = by_name[cname]
                if cg.get("required_for_verdict") is not True or cg.get("passed") is not True:
                    issues.append(
                        f"canonical gate `{cname}` must have `required_for_verdict == true` and `passed == true`"
                    )
                if cname in artifact_backed_gates:
                    ev_p = cg.get("evidence_path")
                    if not isinstance(ev_p, str) or not ev_p.strip():
                        issues.append(f"canonical gate `{cname}` requires a non-empty `evidence_path`")

    return {
        "kind": "proof_packet_validate",
        "packet": str(packet_path),
        "status": data.get("status"),
        "passed": len(issues) == 0,
        "issue_count": len(issues),
        "issues": issues,
    }

"""ArgumentParser definition for the gpu_diag CLI."""
from __future__ import annotations

import argparse
from pathlib import Path

from .codegen_core import list_configured_backends
from .codegen_policy import IMMA_S4_OUT_EPILOGUES, SUPPORTED_OPS
from .config_loader import load_profiles_and_perf_cfg
from .parsing import SKILL_DIR
from .ptxas_tool import DEFAULT_RUNGS

_PROFILE_CHOICES = list(load_profiles_and_perf_cfg()["profile_order"])
_BACKEND_CHOICES = ["auto", *list_configured_backends()]


class _GpuDiagArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that cleanly accepts dash-prefixed values after `--extra` / `--extra-ncu-arg`."""

    def parse_known_args(self, args=None, namespace=None):  # type: ignore[override]
        if args is None:
            import sys
            args = sys.argv[1:]
        norm: list[str] = []
        i = 0
        raw = list(args)
        while i < len(raw):
            tok = raw[i]
            if tok == "--":
                norm.extend(raw[i:])
                break
            if tok in ("--extra", "--extra-ncu-arg") and i + 1 < len(raw) and raw[i + 1].startswith("-"):
                norm.append(f"{tok}={raw[i + 1]}")
                i += 2
                continue
            norm.append(tok)
            i += 1
        return super().parse_known_args(norm, namespace)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = _GpuDiagArgumentParser(description="Universal GPU profiler triage & 100%% coverage gate CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ns = sub.add_parser("nsys", help="Exhaustively analyze .nsys-rep or .sqlite trace.")
    p_ns.add_argument("input", type=Path)
    p_ns.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_ns.add_argument("--min-pct", type=float, default=0.5)
    p_ns.add_argument("--gap-us", type=float, default=10.0)
    p_ns.add_argument("--window-start-ms", type=float, default=None)
    p_ns.add_argument("--window-end-ms", type=float, default=None)
    p_ns.add_argument("--after-kernel", type=str, default=None)
    p_ns.add_argument("--auto-decode", action="store_true", help="Auto-slice window after init/repack kernels to isolate decode.")
    p_ns.add_argument("--rounds", type=int, default=None, help="Decode rounds in window (computes ms/round and calls/round).")
    p_ns.add_argument("--ban-regex", type=str, default=None)
    p_ns.add_argument("--nsys-rules", action="store_true")
    p_ns.add_argument("--full", action="store_true", help="Print full untruncated kernel/gap tables instead of compact digest.")

    p_nc = sub.add_parser("ncu", help="Analyze one or more .ncu-rep/.ncu-repz/.csv files with automatic bottleneck triage.")
    p_nc.add_argument("inputs", type=Path, nargs="+")
    p_nc.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_nc.add_argument("--kernel", type=str, default=None)
    p_nc.add_argument("--per-launch", action="store_true")
    p_nc.add_argument("--kv-bytes", type=float, default=None, help="Theoretical single-pass KV bytes for exact KV_GQA_MULTI_READ (>1.5x) detection.")
    p_nc.add_argument("--raw-metrics", type=str, default=None, help="Comma-separated metric name substrings/regexes to extract from raw/details NCU counters.")
    p_nc.add_argument("--full", action="store_true", help="Print full fix hints and NCU rule descriptions instead of compact 2-line digest.")

    p_nscap = sub.add_parser("nsys-capture", help="Clock-locked nsys capture (--cuda-graph-trace=node, --best-of N) with automatic JSON analysis.")
    p_nscap.add_argument("-o", "--out", type=Path, required=True, help="Output base path for .nsys-rep.")
    p_nscap.add_argument("--json-out", type=Path, default=None, help="Output path for parsed diag_nsys.json.")
    p_nscap.add_argument("--clocks", type=int, default=None, help="Optional SM clock lock MHz (try/finally unlocked).")
    p_nscap.add_argument("--best-of", type=int, default=1, help="Capture N fresh-process runs and select median run (default: 1).")
    p_nscap.add_argument("--max-cv", type=float, default=None, help="Fail closed (exit 1) if best-of-N robust_cv (%%) exceeds threshold or bimodal regime is detected.")
    p_nscap.add_argument("--score-kernel", type=str, default=None, help="Regex of target kernel(s) to score --best-of / --max-cv on (isolates target from L2 scrub/setup helper jitter).")
    p_nscap.add_argument("--cooldown", type=float, default=0.0, help="Cooldown seconds between fresh-process runs (default: 0).")
    p_nscap.add_argument("--no-gpu-lock", action="store_true", help="Disable cross-process fcntl GPU lock.")
    p_nscap.add_argument("--gpu", type=int, default=0, help="GPU index for cross-process lock (default: 0).")
    p_nscap.add_argument("--trace", type=str, default="cuda,nvtx,osrt")
    p_nscap.add_argument("--cuda-graph-trace", choices=["node", "graph"], default="node", help="CUDA graph trace granularity (`node` for per-kernel detail, `graph` for lower overhead on huge graphs).")
    p_nscap.add_argument("--timeout", type=int, default=300, help="Per-run timeout in seconds (default: 300; kills process group on timeout).")
    p_nscap.add_argument("--auto-decode", action="store_true")
    p_nscap.add_argument("--after-kernel", type=str, default=None)
    p_nscap.add_argument("--rounds", type=int, default=None)
    p_nscap.add_argument("--ban-regex", type=str, default=None)
    p_nscap.add_argument("--no-nsys-rules", action="store_true")
    p_nscap.add_argument("--full", action="store_true")
    p_nscap.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Target command after `--`.")

    p_cap = sub.add_parser("ncu-capture", help="Capture 1..N NCU reports (repeatable -k or --from-nsys) with C++ template translation & optional auto-merge.")
    p_cap.add_argument("-o", "--out", type=Path, required=True, help="Output base path (single kernel) or directory (multi-kernel).")
    p_cap.add_argument("-k", "--kernel", action="append", default=[], help="Repeatable kernel base name, C++ template (`k<64, true>`), or regex.")
    p_cap.add_argument("--from-nsys", type=Path, default=None, help="Auto-select hot kernels from diag_nsys.json until --min-cov-pct is reached.")
    p_cap.add_argument("--top", type=int, default=8, help="Max kernels to capture with --from-nsys (default: 8).")
    p_cap.add_argument("--min-cov-pct", type=float, default=75.0, help="Target NSYS kernel coverage %% for --from-nsys (default: 75.0).")
    p_cap.add_argument("--raw-regex", action="store_true", help="Pass `-k` straight through to `ncu -k regex:<k>` without template auto-translation.")
    p_cap.add_argument("-c", "--launch-count", type=int, default=1)
    p_cap.add_argument("-s", "--launch-skip", type=int, default=None)
    p_cap.add_argument("--launch-skip-before-match", type=int, default=None, help="Forward `--launch-skip-before-match N` to `ncu`.")
    p_cap.add_argument("--target-processes", choices=["application-only", "all"], default=None, help="Forward `--target-processes` to `ncu`.")
    p_cap.add_argument("--extra-ncu-arg", "--extra", dest="extra_ncu_args", action="append", default=[], help="Repeatable raw flag forwarded to `ncu` (use `--extra-ncu-arg=--flag=val`).")
    p_cap.add_argument("--set", dest="ncu_set", type=str, default="full")
    p_cap.add_argument("--metrics", type=str, default=None, help="Optional metric list instead of `--set` (faster targeted probe).")
    p_cap.add_argument("--clock-control", type=str, default="none")
    p_cap.add_argument("--clocks", type=int, default=None, help="Optional SM clock lock MHz (try/finally unlocked).")
    p_cap.add_argument("--no-sudo", action="store_true")
    p_cap.add_argument("--json-out", type=Path, default=None, help="Auto-merge all captured .ncu-repz into this diag_ncu.json.")
    p_cap.add_argument("--allow-missing", action="store_true", help="Do not fail batch capture if a selected kernel matched 0 launches.")
    p_cap.add_argument("--timeout", type=int, default=300, help="Per-kernel capture timeout in seconds (default: 300).")
    p_cap.add_argument("--no-gpu-lock", action="store_true", help="Disable cross-process fcntl GPU lock.")
    p_cap.add_argument("--gpu", type=int, default=0, help="GPU index for cross-process lock (default: 0).")
    p_cap.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Target command after `--`.")

    p_au = sub.add_parser("audit", help="Audit binary (cuobjdump STACK=0) and CUDA source (Pure-INT FP materialization gate, bans, dead kernels).")
    p_au.add_argument("--binary", type=Path, default=None)
    p_au.add_argument("--src-dir", "--src", dest="src_dir", type=Path, nargs="+", default=None, help="One or more source directories or CUDA files to audit.")
    p_au.add_argument("--ban-regex", type=str, default=None)
    p_au.add_argument("--strict-int", action="store_true", help="Fail closed (exit 1) if any mutable FP16/FP32 materialization, spill, or ban hit is found.")
    p_au.add_argument("--sync-check", action="store_true", help="Also run LLVM SSA `sync-check` (and `faial --mode sync` on named barriers / clang fallback) across audited .cu files.")
    p_au.add_argument("--faial-cost", action="store_true", help="Also run `faial --mode cost --strict-cost` (exact BC + per-access UA over-fetch) across audited .cu files.")
    p_au.add_argument("--strict-warp", action="store_true", help="With --sync-check, promote non-warp-uniform/partial/dynamic warp-collective findings to HIGH.")
    p_au.add_argument("--sync-arch", type=str, default="sm_89", help="Target SM arch for --sync-check (default: sm_89).")
    p_au.add_argument("--block-dim", "-b", type=int, default=None, help="Optional blockDim.x for --sync-check named-barrier & warp-alignment checks.")
    p_au.add_argument("--allow-warnings", action="store_true", help="Exit 0 instead of exit 2 when only SASS IMAD/MUFU warnings are present (hard --strict-int failures still exit 1).")
    p_au.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_au.add_argument("--full", action="store_true", help="Print full audit tables including SASS pipe breakdown.")

    p_mf = sub.add_parser("manifest", help="Merge nsys + ncu + audit JSONs into grouped numbered F001..F0NN manifest.")
    p_mf.add_argument("--nsys", "--xe-trace", dest="nsys", type=Path, default=None)
    p_mf.add_argument("--ncu", "--xe-hotspots", dest="ncu", type=Path, default=None)
    p_mf.add_argument("--audit", "--xe-audit", dest="audit", type=Path, default=None)
    p_mf.add_argument("--min-kernel-pct", type=float, default=1.5)
    p_mf.add_argument("--min-gap-ms", type=float, default=1.0)
    p_mf.add_argument("--raw", action="store_true", help="Disable finding grouping/deduplication (emit every raw item).")
    p_mf.add_argument("--out", "--json-out", dest="out", type=Path, required=True)
    p_mf.add_argument("--full", action="store_true", help="Print full finding titles and all recipe tags.")

    p_sc = sub.add_parser("scaffold-response", help="Generate schema-valid diag_response.json template for a manifest.")
    p_sc.add_argument("manifest", type=Path)
    p_sc.add_argument("--out", "--json-out", dest="out", type=Path, required=True)

    p_sh = sub.add_parser("show", help="Render compact (default) or --full table for any gpu_diag JSON.")
    p_sh.add_argument("input", type=Path)
    p_sh.add_argument("--top", type=int, default=25)
    p_sh.add_argument("--severity", type=str, default=None, help="Filter manifest by severity, e.g. HIGH or HIGH,MEDIUM")
    p_sh.add_argument("--category", type=str, default=None, help="Substring filter on manifest category/title")
    p_sh.add_argument("--kernel", type=str, default=None, help="Regex filter on kernel name (for ncu / sass-stalls)")
    p_sh.add_argument("--section", type=str, default=None, help="Optional section selector (e.g. `all` to expand all rules/tables)")
    p_sh.add_argument("--all", "--full", action="store_true", dest="show_all", help="Expand full untruncated entries, rule descriptions, fixes, and sub-tables")
    p_sh.add_argument("--json", "--summary-json", action="store_true", dest="as_json", help="Emit JSON output (optionally projected with `--fields`).")
    p_sh.add_argument("--fields", type=str, default=None, help="Comma-separated dot-paths to extract when using `show --json`, e.g. `summary.max_reg,pure_int_gate_passed`.")

    p_cv = sub.add_parser("check-coverage", help="Fail-closed 100%% coverage gate verifying every F001..F0NN has a disposition.")
    p_cv.add_argument("manifest", type=Path)
    p_cv.add_argument("response", type=Path)
    p_cv.add_argument("--headroom", type=Path, default=None, help="Optional diag_headroom.json to enforce anti-rubber-stamp against CONTINUE/FALSE_SATURATION.")
    p_cv.add_argument("--prev-manifest", type=Path, default=None, help="Optional prior diag_manifest.json to enforce NCU coverage continuity (forbids silently dropping --ncu).")
    p_cv.add_argument("--out", "--json-out", dest="out", type=Path, default=None, help="Optional JSON output path (kind=coverage, directly consumable by proof-packet --coverage).")

    p_df = sub.add_parser("diff", help="Compare two nsys/ncu JSON dumps (or a multi-context --matrix) and fail on regressions.")
    p_df.add_argument("before", type=Path, nargs="?", default=None)
    p_df.add_argument("after", type=Path, nargs="?", default=None)
    p_df.add_argument("--base", type=Path, default=None, help="Alias for positional `before` report.")
    p_df.add_argument("--cand", type=Path, default=None, help="Alias for positional `after` report.")
    p_df.add_argument("--before-rounds", type=int, default=None)
    p_df.add_argument("--after-rounds", type=int, default=None)
    p_df.add_argument("--matrix", nargs="+", default=None, help="Multi-context pairs: 4K=b4.json:a4.json 16K=b16.json:a16.json")
    p_df.add_argument("--max-regress-pct", type=float, default=3.0)
    p_df.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_df.add_argument("--full", action="store_true")

    sub.add_parser("env-check", help="Verify quiet GPU box (clocks, P-state, active processes, nvtop pollers, THP, perf_event_paranoid).")

    p_cf = sub.add_parser("cost-fit", help="Fit linear cost model `y = a + b*x` from CSV or directly from `--nsys X=diag.json ...` to split constant vs variable ceiling.")
    p_cf.add_argument("csv", type=Path, nargs="?", default=None)
    p_cf.add_argument("--y", default="ms", help="Dependent time column for CSV mode (default: ms)")
    p_cf.add_argument("--x", default=None, help="Comma-separated regressor column(s) for CSV mode, e.g. `rows` or `rows,rows_x_miss`")
    p_cf.add_argument("--nsys", nargs="+", default=None, help="Fit directly from nsys JSONs: `4=d4k.json 16=d16k.json 64=d64k.json`")
    p_cf.add_argument("--x-name", default="x", help="Regressor label for --nsys mode (e.g. ctx_k, nodes)")
    p_cf.add_argument("--metric", default="auto", help="Summary metric for --nsys mode: auto (ms_per_round else window_ms), window_ms, gpu_busy_ms, gpu_idle_ms, ms_per_round")
    p_cf.add_argument("--short-prompt-long-decode", type=Path, default=None, help="Short-prompt (N_TOK<=256) + long-decode (pos>=16K) nsys JSON to verify Prompt-length != Decode-context invariant.")
    p_cf.add_argument("--decode-pos", type=float, default=None, help="Context position (in same units as --nsys x values) for matching --short-prompt-long-decode.")
    p_cf.add_argument("--allow-flat-sweep", action="store_true", help="Do not exit 1 when --nsys traces have identical launches/grids and flat timing (for genuinely O(1) benchmarks).")

    p_rc = sub.add_parser("recipes", help="Search (BM25 full-text or regex), filter by domain/op/backend, or read full markdown cards from the recipe KB index.")
    p_rc.add_argument("--read", "--id", "--show", dest="read", nargs="+", default=None, help="Print full markdown text of one or more recipe IDs")
    p_rc.add_argument("--list-domains", action="store_true", help="List all KB domains, recipe counts, backends, and per-domain index paths")
    p_rc.add_argument("--domain", type=str, default=None, help="Filter by KB domain (comma-separated, e.g. intel-xe, attention-kv, gemm-quant, metal)")
    p_rc.add_argument("--search", type=str, default=None, help="BM25 full-text search across metadata + full markdown bodies of all recipes")
    p_rc.add_argument("--op", type=str, default=None, help="Filter by op substring (e.g. attention, gemm, rmsnorm, gdn, moe, e2e)")
    p_rc.add_argument("--bottleneck", type=str, default=None, help="Filter by bottleneck substring (e.g. memory-bandwidth, host-sync, launch-overhead)")
    p_rc.add_argument("--backend", type=str, default="cuda", help="Target backend: cuda | sycl | vulkan | metal | any | all (default: cuda)")
    p_rc.add_argument("--verdict", type=str, default=None, help="Filter by verdict: WIN | CONDITIONAL | ANTI (comma-separated)")
    p_rc.add_argument("--source", type=str, default=None, help="Filter by source: core | kb")
    p_rc.add_argument("--query", type=str, default=None, help="Regex search across id/op/bottleneck/hook")
    p_rc.add_argument("--top", "--limit", dest="top", type=int, default=25)
    p_rc.add_argument("--json", action="store_true", dest="as_json")
    p_rc.add_argument("--full", action="store_true")

    p_hr = sub.add_parser("headroom", help="Build conserved 4-bucket headroom ledger (physical_floor + kernel_excess + idle + unattributed == ref) & detect GPU-busy 99%% false saturation.")
    p_hr.add_argument("--nsys", "--xe-trace", dest="nsys", type=Path, required=True)
    p_hr.add_argument("--ncu", "--xe-hotspots", dest="ncu", type=Path, default=None)
    p_hr.add_argument("--reference-ms", type=float, default=None, help="Untraced reference time (ms/round or ms/window) to measure observer overhead.")
    p_hr.add_argument("--bytes-per-round", type=float, default=None, help="Total GB moved per round/step (weights + KV + state + head).")
    p_hr.add_argument("--bw-gb-s", type=float, default=None, help="Measured attainable BW (GB/s) from cold-L2 keep-warm probe.")
    p_hr.add_argument("--t0-us", type=float, default=1.5, help="Per-launch fixed dispatch overhead in us (default: 1.5).")
    p_hr.add_argument("--rounds", type=int, default=None)
    p_hr.add_argument("--constraint-tax-pct", type=float, default=0.0)
    p_hr.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_hr.add_argument("--full", action="store_true")

    p_ad = sub.add_parser("advise", help="Generate deduplicated action plan, ANTI trap warnings, and CONTINUE/DIAGNOSE/PIVOT/STOP verdict.")
    p_ad.add_argument("input", type=Path, help="Path to diag_manifest.json, diag_nsys.json, diag_ncu.json, or diag_audit.json")
    p_ad.add_argument("--backend", type=str, default="cuda", help="Target backend: cuda | metal | any | all (default: cuda)")
    p_ad.add_argument("--framework", type=str, default="auto", choices=["auto", "native", "pytorch", "all"], help="Filter PyTorch-only recipes on native CUDA C++ traces (default: auto)")
    p_ad.add_argument("--headroom", type=Path, default=None, help="Optional diag_headroom.json from `gpu_diag.py headroom`")
    p_ad.add_argument("--ledger", type=Path, default=None, help="Optional experiment hypothesis ledger JSONL to flag ALREADY_TESTED_LOSE items.")
    p_ad.add_argument("--top", type=int, default=12)
    p_ad.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_ad.add_argument("--full", action="store_true", help="Print full per-finding breakdown and method guardrails.")

    p_ss = sub.add_parser("sass-stalls", help="Extract top per-line SASS stall / bank-conflict / uncoalesced hotspots from .ncu-rep/.ncu-repz.")
    p_ss.add_argument("inputs", type=Path, nargs="+")
    p_ss.add_argument("--kernel", type=str, default=None)
    p_ss.add_argument("--top", type=int, default=5)
    p_ss.add_argument("--sort", choices=["stalls", "conflicts", "global", "divergence", "all"], default="stalls")
    p_ss.add_argument("--min-nway", type=int, default=0)
    p_ss.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_ss.add_argument("--full", action="store_true", help="Print top 20 untruncated SASS instructions per kernel.")

    p_sc2 = sub.add_parser("sass-conflicts", help="Extract per-line SMEM bank-conflict (L1 Conflicts Shared N-Way) & global excessive hotspots from .ncu-rep*.")
    p_sc2.add_argument("inputs", type=Path, nargs="+")
    p_sc2.add_argument("--kernel", type=str, default=None)
    p_sc2.add_argument("--top", type=int, default=10)
    p_sc2.add_argument("--min-nway", type=int, default=2)
    p_sc2.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_sc2.add_argument("--full", action="store_true")

    p_fa = sub.add_parser("faial", help="Unified Docker Faial runner (drf/sync/bc/ua/cost/all) with constexpr AST folding, warp shims, and fail-closed warnings.")
    p_fa.add_argument("target", type=Path, help="CUDA .cu or .cuh file to analyze.")
    p_fa.add_argument("--mode", choices=["drf", "sync", "bc", "ua", "ua-sat", "active", "count", "cost", "all"], default="drf")
    p_fa.add_argument("-b", "--block-dim", type=str, default="128")
    p_fa.add_argument("-g", "--grid-dim", type=str, default=None)
    p_fa.add_argument("--arch", type=str, default="sm_89")
    p_fa.add_argument("--kernel", type=str, default=None)
    p_fa.add_argument("-I", "--include-dir", action="append", type=Path, default=[])
    p_fa.add_argument("-D", "--define", action="append", default=[])
    p_fa.add_argument("-p", "--param", action="append", default=[])
    p_fa.add_argument("--instantiate", action="append", default=[], help="Explicit template instantiation for .cuh headers (repeatable).")
    p_fa.add_argument("--no-fold-constexpr", action="store_true", help="Disable automatic constexpr JSON AST folding.")
    p_fa.add_argument("--rules", type=Path, default=None)
    p_fa.add_argument("--shims", type=Path, default=None)
    p_fa.add_argument("--timeout", type=int, default=45, help="Per-mode OS timeout in seconds (default: 45).")
    p_fa.add_argument("--z3-timeout-ms", type=int, default=15000)
    p_fa.add_argument("--logic", type=str, default=None)
    p_fa.add_argument("--array", type=str, default=None)
    p_fa.add_argument("--strict-cost", action="store_true", help="Fail closed (exit 1) when proven exact bc > 0 or ua over-fetch >= --ua-overfetch-ratio.")
    p_fa.add_argument("--allow-cost-warnings", action="store_true", help="Return exit 0 (instead of exit 2) on FAIAL_BC_NONZERO / FAIAL_UA_UNCOALESCED warnings after NCU proof.")
    p_fa.add_argument("--include-header-kernels", action="store_true", help="Also analyze __global__ kernels defined in transitively #include'd headers (default: isolate kernels defined in target file when target defines >=1 kernel).")
    p_fa.add_argument("--ua-overfetch-ratio", type=float, default=2.0, help="Global sectors/access over-fetch multiplier vs coalesced element-width ideal that triggers FAIAL_UA_UNCOALESCED (default: 2.0).")
    p_fa.add_argument("--image", type=str, default=None, help="Optional Docker image override (default: gpu-triage-faial:2024.08).")
    p_fa.add_argument("--no-auto-build", action="store_true", help="Fail closed instead of auto-building a missing managed Docker image.")
    p_fa.add_argument("--docker-reuse", choices=["pool", "session", "none"], default=None, help="Container reuse mode (default: pool).")
    p_fa.add_argument("-j", "--jobs", type=int, default=None, help="Parallel worker threads across Faial modes (default: GPU_TRIAGE_JOBS or min(4, CPUs); 1=serial).")
    p_fa.add_argument("--fail-fast", action="store_true", default=None, help="Early exit on first hard failure, cancelling in-flight/remaining Faial modes (also via GPU_TRIAGE_FAIL_FAST=1).")
    p_fa.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_fa.add_argument("--full", action="store_true")

    p_pm = sub.add_parser("ptxas-matrix", help="Cross-rung CUDA cubin + ptxas -v + SASS spill/trampoline matrix (sm_61..sm_121a).")
    p_pm.add_argument("source", type=Path)
    p_pm.add_argument("--archs", type=str, default=",".join(DEFAULT_RUNGS), help="Comma-separated SM list (default: sm_61..sm_120a).")
    p_pm.add_argument("-I", "--include-dir", action="append", type=Path, default=[])
    p_pm.add_argument("-D", "--define", action="append", default=[])
    p_pm.add_argument("--max-regs", type=int, default=None)
    p_pm.add_argument("--block-threads", type=int, default=128)
    p_pm.add_argument("--use-fast-math", action="store_true", help="Opt into blanket --use_fast_math (OFF by default per BAN-02)")
    p_pm.add_argument("--no-fast-math", action="store_true", help="Legacy compat no-op (fast math is now OFF by default)")
    p_pm.add_argument("--allow-noinline", action="store_true", help="Allow ELF-verified user __device__ __noinline__ phase helpers strictly when STACK==0B and STL/LDL==0 (compiler slowpaths, SHFL_TRAMPOLINE_SPILL, and CALL.ABS still fail closed).")
    p_pm.add_argument("--allow-noinline-regex", type=str, default=None, help="Allow only ELF-verified user __noinline__ helper names matching this regex (implies --allow-noinline).")
    p_pm.add_argument("--strict-sync", action="store_true", help="Fail closed on advisory SASS L1_WIPE_IN_SPIN_LOOP warnings in addition to hard CP_ASYNC_MISSING_WAIT errors.")
    p_pm.add_argument("--strict-occ", action="store_true", help="Fail closed when a kernel crosses a register staircase occupancy cliff (+1..16 regs over tier causing >=25%% CTA/SM drop).")
    p_pm.add_argument("--docker-modern", action="store_true")
    p_pm.add_argument("--legacy-image", type=str, default=None, help="Optional legacy CUDA 12.4 Docker image override.")
    p_pm.add_argument("--modern-image", type=str, default=None, help="Optional modern CUDA Docker image override.")
    p_pm.add_argument("--no-auto-build", action="store_true", help="Fail closed instead of auto-building missing managed Docker images.")
    p_pm.add_argument("--docker-reuse", choices=["pool", "session", "none"], default=None, help="Container reuse mode (default: pool).")
    p_pm.add_argument("-j", "--jobs", type=int, default=None, help="Parallel worker threads across SM archs (default: GPU_TRIAGE_JOBS or min(6, CPUs); 1=serial).")
    p_pm.add_argument("--fail-fast", action="store_true", default=None, help="Early exit on first hard arch failure, cancelling in-flight/remaining SM compiles (also via GPU_TRIAGE_FAIL_FAST=1).")
    p_pm.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_pm.add_argument("--full", action="store_true")

    p_dk = sub.add_parser("docker", help="Manage self-contained Docker images and reusable warm containers (status|build|ensure|warm|down|prune).")
    dk_sub = p_dk.add_subparsers(dest="docker_cmd", required=True)
    p_dks = dk_sub.add_parser("status", help="Inspect daemon, managed images (ready/stale/missing), and active warm containers.")
    p_dks.add_argument("targets", nargs="*", default=[])
    p_dks.add_argument("--json", action="store_true", dest="as_json")
    p_dks.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_dks.add_argument("--full", action="store_true")

    p_dkb = dk_sub.add_parser("build", help="Build one or more bundled Docker images (faial|cuda-legacy|cuda-modern|all).")
    p_dkb.add_argument("targets", nargs="+")
    p_dkb.add_argument("--no-cache", action="store_true")
    p_dkb.add_argument("--build-arg", action="append", default=[])
    p_dkb.add_argument("--out", "--json-out", dest="out", type=Path, default=None)

    p_dke = dk_sub.add_parser("ensure", help="Idempotently ensure managed Docker images exist (auto-building missing images).")
    p_dke.add_argument("targets", nargs="+")
    p_dke.add_argument("--rebuild-stale", action="store_true")
    p_dke.add_argument("--out", "--json-out", dest="out", type=Path, default=None)

    p_dkw = dk_sub.add_parser("warm", help="Start or reuse warm pool containers covering workspace + tmp paths.")
    p_dkw.add_argument("targets", nargs="*", default=["faial"])
    p_dkw.add_argument("--mount", action="append", type=Path, default=[])
    p_dkw.add_argument("--ttl", type=int, default=None)
    p_dkw.add_argument("--no-auto-build", action="store_true")
    p_dkw.add_argument("--out", "--json-out", dest="out", type=Path, default=None)

    p_dkd = dk_sub.add_parser("down", help="Stop and remove active managed warm containers.")
    p_dkd.add_argument("targets", nargs="*", default=[])
    p_dkd.add_argument("--out", "--json-out", dest="out", type=Path, default=None)

    p_dkp = dk_sub.add_parser("prune", help="Stop all managed containers and optionally remove managed images.")
    p_dkp.add_argument("--images", action="store_true", help="Also remove managed gpu-triage-* Docker images.")
    p_dkp.add_argument("--out", "--json-out", dest="out", type=Path, default=None)

    p_san = sub.add_parser("sanitize", help="Run all 4 compute-sanitizer tools (memcheck, initcheck[all], racecheck[hazard], synccheck) fail-closed.")
    p_san.add_argument("--tools", type=str, default="memcheck,initcheck,racecheck,synccheck")
    p_san.add_argument("--kernel-name", type=str, default=None)
    p_san.add_argument("--print-limit", type=int, default=20)
    p_san.add_argument("--launch-timeout", type=int, default=60, help="Per-kernel launch timeout in seconds passed to compute-sanitizer (default: 60).")
    p_san.add_argument("--timeout", type=int, default=180)
    p_san.add_argument("--no-gpu-lock", action="store_true", help="Disable cross-process fcntl GPU lock.")
    p_san.add_argument("--gpu", type=int, default=0, help="GPU index for cross-process lock (default: 0).")
    p_san.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_san.add_argument("--full", action="store_true")
    p_san.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Target command after `--`.")

    p_hy = sub.add_parser("hygiene", help="Single-pass CUDA/C++ LOC, ASCII, __CUDA_ARCH__, static ban, Pure-INT FP, dead helper, and jscpd clone gate.")
    p_hy.add_argument("paths", type=Path, nargs="+")
    p_hy.add_argument("--max-cu-loc", type=int, default=3000)
    p_hy.add_argument("--max-cpp-loc", type=int, default=2000)
    p_hy.add_argument("--max-k0-loc", type=int, default=1200)
    p_hy.add_argument("--ban-regex", type=str, default=None)
    p_hy.add_argument("--min-dup-lines", type=int, default=6, help="jscpd minimum lines per clone (default: 6).")
    p_hy.add_argument("--min-dup-tokens", type=int, default=50, help="jscpd minimum tokens per clone (default: 50).")
    p_hy.add_argument("--max-dup-clones", type=int, default=0, help="Max allowed jscpd clones before failing (default: 0).")
    p_hy.add_argument("--no-dup-check", action="store_true", help="Disable jscpd duplicate-code check.")
    p_hy.add_argument("--no-naming", action="store_true", help="Suppress advisory naming-convention recommendations.")
    p_hy.add_argument("--check-dead-helpers", action="store_true", help="Force dead __device__/inline helper scan even on isolated header files.")
    p_hy.add_argument("--no-dead-helpers", action="store_true", help="Disable dead __device__/inline helper scan.")
    p_hy.add_argument("--strict", action="store_true", help="Exit 1 on any HIGH violation (incl. clones & dead helpers) or non-ASCII line.")
    p_hy.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_hy.add_argument("--full", action="store_true")

    p_sync = sub.add_parser("sync-check", help="Static CUDA barrier-divergence & ITS uniformity checker via Clang + LLVM UniformityAnalysis.")
    p_sync.add_argument("source", type=Path, help="CUDA .cu or .cuh file to analyze.")
    p_sync.add_argument("--arch", type=str, default="sm_89")
    p_sync.add_argument("-I", "--include-dir", action="append", type=Path, default=[])
    p_sync.add_argument("-D", "--define", action="append", default=[])
    p_sync.add_argument("--instantiate", action="append", default=[], help="Explicit template instantiation for .cuh headers (repeatable).")
    p_sync.add_argument("--kernel", type=str, default=None, help="Optional regex filter on kernel/function name.")
    p_sync.add_argument("--strict-warp", action="store_true", help="Also fail closed (exit 1) on non-warp-uniform full-mask warp collectives.")
    p_sync.add_argument("-b", "--block-dim", type=int, default=None, help="Optional launch blockDim.x for warp-alignment (`%%32`) and named-barrier `cnt <= blockDim` checks.")
    p_sync.add_argument("--timeout", type=int, default=60)
    p_sync.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_sync.add_argument("--full", action="store_true")

    p_tr = sub.add_parser("triage", help="One-shot pipeline: manifest + headroom + advise + scaffold-response (+ optional recipe cards).")
    p_tr.add_argument("--nsys", "--xe-trace", dest="nsys", type=Path, default=None)
    p_tr.add_argument("--ncu", "--xe-hotspots", dest="ncu", type=Path, default=None)
    p_tr.add_argument("--audit", "--xe-audit", dest="audit", type=Path, default=None)
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.add_argument("--backend", type=str, default="cuda")
    p_tr.add_argument("--framework", type=str, default="auto", choices=["auto", "native", "pytorch", "all"])
    p_tr.add_argument("--bytes-per-round", type=float, default=None)
    p_tr.add_argument("--bw-gb-s", type=float, default=None)
    p_tr.add_argument("--rounds", type=int, default=None)
    p_tr.add_argument("--reference-ms", type=float, default=None)
    p_tr.add_argument("--read-recipes", type=int, default=2, help="Print full markdown of top N recommended recipes (default: 2; 0 disables).")
    p_tr.add_argument("--ledger", type=Path, default=None, help="Optional experiment hypothesis ledger JSONL to surface ALREADY_TESTED_LOSE warnings.")
    p_tr.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_tr.add_argument("--full", action="store_true")

    p_sv = sub.add_parser("sass-verify", help="Verify compiled binary SASS contains required instructions AND lacks forbidden degradations.")
    p_sv.add_argument("binary", type=Path, nargs="?", default=None, help="Compiled CUDA executable, .so, or .cubin.")
    p_sv.add_argument("--expect", nargs="+", default=[], help="Expected SASS method ID(s), e.g. cody_waite_exp2 aligned_vec_copy imma_s8.")
    p_sv.add_argument("--kernel", type=str, default=None, help="Regex filter on mangled/demangled kernel function name.")
    p_sv.add_argument("--signatures", type=Path, default=None, help="Optional custom JSON signature registry.")
    p_sv.add_argument("--list-methods", action="store_true", help="List all built-in SASS verification method IDs and exit.")
    p_sv.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_sv.add_argument("--full", action="store_true")

    p_si = sub.add_parser("sass-inspect", help="Inspect per-kernel SASS resources (REG/STACK/SMEM), opcode histogram, and filtered SASS snippets.")
    p_si.add_argument("binary", type=Path, help="Compiled CUDA executable, .so, or .cubin.")
    p_si.add_argument("--kernel", type=str, default=None, help="Regex filter on mangled/demangled kernel function name.")
    p_si.add_argument("--grep", type=str, default=None, help="Optional regex filter to extract matching SASS lines with context.")
    p_si.add_argument("--context", type=int, default=2, help="Context instructions before/after each --grep match (default: 2).")
    p_si.add_argument("--resources-only", action="store_true", help="Only parse `--dump-resource-usage` without disassembling full SASS.")
    p_si.add_argument("--top", "--limit", dest="top", type=int, default=25)
    p_si.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_si.add_argument("--full", action="store_true")

    p_kbl = sub.add_parser("kb-lint", help="Fail-closed integrity & 3-signal duplicate linter across KB index, recipe cards, cross-links, leaks, and portability.")
    p_kbl.add_argument("--skill-dir", type=Path, default=SKILL_DIR)
    p_kbl.add_argument("--no-doc-counts", action="store_true", help="Skip checking documented count sync in SKILL.md / references/*.md.")
    p_kbl.add_argument("--no-portability", action="store_true", help="Skip checking bundled Docker files and portability token rules.")
    p_kbl.add_argument("--no-dupe-check", action="store_true", help="Skip pure-stdlib 3-signal duplicate recipe detection.")
    p_kbl.add_argument("--check-card", type=Path, default=None, help="Check a draft/new recipe `.md` against all indexed KB cards for duplicates/overlap.")
    p_kbl.add_argument("--hard-dupe-cosine", type=float, default=0.50, help="Hard fail-closed TF-IDF cosine threshold (default: 0.50).")
    p_kbl.add_argument("--warn-dupe-cosine", type=float, default=0.42, help="Advisory near-duplicate TF-IDF cosine threshold (default: 0.42).")
    p_kbl.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_kbl.add_argument("--full", action="store_true")

    p_kbr = sub.add_parser("kb-reindex", help="Organize KB cards by canonical domain (`config/kb_domains.toml`) and compile master + per-domain indexes.")
    p_kbr.add_argument("--skill-dir", type=Path, default=SKILL_DIR)
    p_kbr.add_argument("--move-files", action="store_true", help="Move recipe `.md` files into their canonical domain subdirectories and rewrite relative cross-links.")
    p_kbr.add_argument("--check", action="store_true", help="Fail-closed dry-run: exit 1 if any recipe path or compiled master/domain index is out of date.")
    p_kbr.add_argument("--json", action="store_true", dest="as_json")
    p_kbr.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_kbr.add_argument("--full", action="store_true")

    p_cgl = sub.add_parser("codegen-lint", help="Fail-closed self-integrity linter for codegen Python modules, CUDA templates, and runtime ABI.")
    p_cgl.add_argument("--skill-dir", type=Path, default=SKILL_DIR)
    p_cgl.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_cgl.add_argument("--full", action="store_true")

    p_cpg = sub.add_parser("codegen-perf-gate", help="Two-tier perf gate: offline 9-rung SASS hot-loop roofline + live calibrated SOL%%, sanitizer, and NCU hardware-clean checks.")
    p_cpg.add_argument("--backend", choices=_BACKEND_CHOICES, default="auto", help="Codegen backend from `config/backends.toml` (default: auto).")
    p_cpg.add_argument("--mode", choices=["offline", "live", "all"], default="offline")
    p_cpg.add_argument("--rungs", type=str, default=None, help="Comma-separated rung IDs for offline mode (default: all 9).")
    p_cpg.add_argument("--profiles", type=str, default=None, help="Comma-separated profile IDs for live mode (default: all 8).")
    p_cpg.add_argument("--lock-clock", type=int, default=None, help="Pin GPU SM clock in MHz during live runs (guaranteed unlock on exit).")
    p_cpg.add_argument("--ncu", action="store_true", help="Run NCU hardware-clean gate (shared_bc_total==0, ld_B/sec>=24, warp idle guard).")
    p_cpg.add_argument("--no-sanitize", action="store_true", help="Skip 4/4 compute-sanitizer during live runs.")
    p_cpg.add_argument("--proven-floor", type=Path, default=None, help="Optional JSON mapping role -> {floor_pct, ncu_proof}.")
    p_cpg.add_argument("--validate-predictor", action="store_true", help="Compare offline est_sol_pct vs L2-cold live actual_sol_pct.")
    p_cpg.add_argument("--baseline", type=Path, default=None, help="Path to `bench_baseline_<sm>.json` for fail-closed PERF_REGRESSION check (or write target with --update-baseline).")
    p_cpg.add_argument("--update-baseline", action="store_true", help="Write/refresh the `--baseline` snapshot.")
    p_cpg.add_argument("--max-regress-pct", type=float, default=3.0, help="Max allowed regression %% on median_ms / sol_pct (default: 3.0).")
    p_cpg.add_argument("--ledger", type=Path, default=None, help="Optional JSONL hypothesis ledger path to append result.")
    p_cpg.add_argument("--gpu", type=int, default=0)
    p_cpg.add_argument("--json", dest="as_json", action="store_true")
    p_cpg.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_cpg.add_argument("--full", action="store_true")

    p_rs = sub.add_parser("route-sim", help="Simulate MoE expert cache policies (random/static/oracle/lru/heat/belady) on a router JSONL trace.")
    p_rs.add_argument("trace", type=Path, nargs="?", default=None, help="Router trace JSONL (`{t, layer, experts, [phase]}`).")
    p_rs.add_argument("--demo", choices=["skewed", "uniform"], default=None, help="Run on a synthetic demo trace.")
    p_rs.add_argument("--phase", type=str, default=None, help="Optional phase filter (`prefill` or `decode`).")
    p_rs.add_argument("--slots", type=int, default=None, help="Resident experts in VRAM per layer.")
    p_rs.add_argument("--fraction", type=float, default=0.5, help="Share of experts in VRAM per layer (default: 0.5).")
    p_rs.add_argument("--experts", type=int, default=None, help="Total experts per layer (default: max id + 1).")
    p_rs.add_argument("--split", type=float, default=0.5, help="Train/test split share (default: 0.5).")
    p_rs.add_argument("--decay", type=float, default=0.9)
    p_rs.add_argument("--decay-every", type=int, default=256)
    p_rs.add_argument("--hyst", type=float, default=1.25)
    p_rs.add_argument("--swaps", type=int, default=1)
    p_rs.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_rs.add_argument("--json", action="store_true", dest="as_json")
    p_rs.add_argument("--full", action="store_true")

    p_lg = sub.add_parser("ledger", help="Manage structured experiment hypothesis ledger with mandatory `revisit_when` discipline.")
    lg_sub = p_lg.add_subparsers(dest="ledger_cmd", required=True)
    p_lga = lg_sub.add_parser("add", help="Record a tested hypothesis verdict (`WIN|LOSE|NOISE|CONDITIONAL`).")
    p_lga.add_argument("--file", type=Path, required=True, help="Ledger JSONL path.")
    p_lga.add_argument("--id", dest="hypothesis_id", type=str, required=True)
    p_lga.add_argument("--category", type=str, required=True)
    p_lga.add_argument("--verdict", type=str, required=True, choices=["WIN", "LOSE", "NOISE", "CONDITIONAL"])
    p_lga.add_argument("--summary", type=str, required=True)
    p_lga.add_argument("--revisit-when", type=str, default="", help="Required non-empty condition when verdict is LOSE or NOISE.")
    p_lga.add_argument("--recipe-id", type=str, default=None)
    p_lga.add_argument("--metrics", type=str, default=None, help="JSON object string or short metric note.")
    p_lga.add_argument("--conditions", type=str, default="", help="Comma-separated condition tags, e.g. sm_89,ctx_64k,M=24.")
    p_lga.add_argument("--commit-sha", type=str, default=None)

    p_lgl = lg_sub.add_parser("list", help="List recorded hypotheses.")
    p_lgl.add_argument("--file", type=Path, required=True)
    p_lgl.add_argument("--category", type=str, default=None)
    p_lgl.add_argument("--verdict", type=str, default=None)
    p_lgl.add_argument("--condition", type=str, default=None)
    p_lgl.add_argument("--history", action="store_true")

    p_lgc = lg_sub.add_parser("check", help="Check whether a proposed idea/recipe already failed (`ALREADY_TESTED_LOSE`).")
    p_lgc.add_argument("--file", type=Path, required=True)
    p_lgc.add_argument("--query", type=str, default=None)
    p_lgc.add_argument("--recipe-id", action="append", default=[])
    p_lgc.add_argument("--category", type=str, default=None)

    p_ab = sub.add_parser("ablate", help="Run single-method attribution (`attribution_ms = ms_ablated - ms_champion`) under gpu_lock.")
    p_ab.add_argument("--champion", type=str, required=True, help="Champion command string.")
    p_ab.add_argument("--variant", action="append", default=[], required=True, help="Repeatable `method_name=<ablated cmd>`.")
    p_ab.add_argument("--warmup", type=int, default=1)
    p_ab.add_argument("--iters", type=int, default=5)
    p_ab.add_argument("--noise-pct", type=float, default=2.0)
    p_ab.add_argument("--clocks", type=int, default=None)
    p_ab.add_argument("--metric-regex", type=str, default=None, help="Optional regex with capture group 1 extracting ms from stdout/stderr.")
    p_ab.add_argument("--timeout", type=int, default=180)
    p_ab.add_argument("--strict", action="store_true", help="Exit 1 if any variant failed or was flagged HARMFUL_OR_NOOP_REMOVE.")
    p_ab.add_argument("--no-gpu-lock", action="store_true")
    p_ab.add_argument("--gpu", type=int, default=0)
    p_ab.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_ab.add_argument("--full", action="store_true")

    p_pp = sub.add_parser("proof-packet", help="Build or validate a self-verifying workload proof packet with auto-computed `not_proven` gate.")
    p_pp.add_argument("--validate", type=Path, default=None, help="Validate an existing proof packet JSON instead of building one.")
    p_pp.add_argument("--workload", type=str, default="unspecified")
    p_pp.add_argument("--claim", type=str, default="unspecified")
    p_pp.add_argument("--nsys", "--xe-trace", dest="nsys", type=Path, default=None)
    p_pp.add_argument("--ncu", "--xe-hotspots", dest="ncu", type=Path, default=None)
    p_pp.add_argument("--headroom", type=Path, default=None)
    p_pp.add_argument("--audit", "--xe-audit", dest="audit", type=Path, default=None)
    p_pp.add_argument("--faial", type=Path, default=None)
    p_pp.add_argument("--sanitize", type=Path, default=None)
    p_pp.add_argument("--ptxas", type=Path, default=None)
    p_pp.add_argument("--sass-verify", type=Path, default=None)
    p_pp.add_argument("--diff", type=Path, default=None)
    p_pp.add_argument("--coverage", type=Path, default=None)
    p_pp.add_argument("--parity-passed", action="store_true", help="Attest that 2-turn / FP64 numerical parity passed.")
    p_pp.add_argument("--parity-note", "--parity-detail", dest="parity_note", type=str, default="")
    p_pp.add_argument("--no-path-check", action="store_true", help="For --validate: skip checking that evidence paths exist on disk.")
    p_pp.add_argument("--strict", action="store_true", help="Fail closed (exit 1) unless status==verdict and not_proven is empty.")
    p_pp.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_pp.add_argument("--full", action="store_true")

    p_cg = sub.add_parser(
        "codegen",
        help="Synthesize and auto-verify a target-SM CUDA kernel (all ops incl. `embed`, `sample`, `spec_ctrl`, `norm_quant`, `attn_*`, `imma*`, `gemv`, `moe_*`, `gdn_ssm`, `train_*`, `sublayer_l2`), or inspect `--catalog`.",
    )
    p_cg.add_argument(
        "--catalog",
        action="store_true",
        help="Print the complete accuracy x VRAM x bandwidth constructor catalog (all ops, KV codecs, residual dtypes, KB knobs) and exit.",
    )
    p_cg.add_argument(
        "--op",
        type=str,
        default=None,
        choices=list(SUPPORTED_OPS),
        help="Kernel family (required unless `--catalog`).",
    )
    p_cg.add_argument("--sm", type=str, default=None, help="Target SM architecture (e.g. sm_61, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_120a; optional when `--rung` is passed).")
    p_cg.add_argument(
        "--rung",
        type=str,
        default=None,
        choices=["r0_dp4a", "r0b_volta", "r1_turing", "r2_ampere", "r2_ampere_dc", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"],
        help="Target ISA rung (resolves to canonical anchor SM when `--sm` is omitted; validated against `--sm` when both given).",
    )
    p_cg.add_argument("--sm-count", type=int, default=None, help="Target GPU SM count for wave balancing (default: live libcuda+cuda.h probe when CC matches).")
    p_cg.add_argument("--l2-mb", type=float, default=None, help="Target GPU L2 cache size in MiB for closed-form GROUP_M (default: live probe when CC matches).")
    p_cg.add_argument("--vram-gb", type=float, default=None, help="Target GPU VRAM budget in GiB for Split-KV/Split-K partial workspace capping (default: live libcuda probe).")
    p_cg.add_argument("--batch-size", type=int, default=1, help="Batch size for `attn_decode` Split-KV wave balancing (default: 1).")
    p_cg.add_argument("--n-q-heads", type=int, default=32, help="Query head count for `attn_decode` wave planning (default: 32).")
    p_cg.add_argument("--n-kv-heads", type=int, default=8, help="KV head count for `attn_decode` wave planning (default: 8).")
    p_cg.add_argument("--split-kv", type=str, default=None, help="Deterministic 2-stage Split-KV mode for `attn_decode`: `off`, `auto`, or integer in [1, 64] (0 ATOM/RED).")
    p_cg.add_argument("--split-size", type=int, default=None, help="Constant KV chunk size in tokens for `--batch-invariant` / fixed Split-KV (multiple of page_tokens).")
    p_cg.add_argument("--batch-invariant", action="store_true", help="Fix reduction topology across batch sizes (constant `split_size` for Split-KV, `n_splits=1` for Split-K).")
    p_cg.add_argument("--split-k", type=str, default=None, help="Deterministic 2-step Split-K / persistent Stream-K mode for SwapAB `imma` / `imma_s4`: `off`, `auto`, `streamk` (SwapAB `imma` plain/fp32), or integer in [1, 10] (0 ATOM/RED).")
    p_cg.add_argument("--d-m-ptr", action="store_true", help="Accept device-side `const int* d_m_ptr` active-row count for CUDA Graph variable-M launches.")
    p_cg.add_argument(
        "--quant",
        type=str,
        default=None,
        help=(
            "Quant / mode (`gemv`: q8_0..trellis_8b_pair, nvfp4, mxfp8, fp8_e4m3_b128, fp8_e5m2_b128, GGUF q2_k..q6_k/iq*/tq*/ptq1_0/trit5/q1_0_g128; "
            "`imma`: int8..trellis_8b_pair, nvfp4_k16, nvfp4_qmma, mxfp8, fp8_e4m3_b128, fp8_e5m2_b128, GGUF; "
            "`imma_s4`: w4a4|w2a4|w158a4|w158a8_dual|w4a4_keeper; "
            "`attn_decode`: q8_kv|k5v5_kv|k5v4_kv|k4v4_kv|k5v5_peel_hi4|k4v3_kv|k4v2_kv|k3v3_kv|bmma_1b_screen; "
            "`lm_head_screen`: q8_cert|bitplane_screen; "
            "`repack`: flat_k16b|w8a8_g128|ozaki2_soa|k5v5_split|q8_inplace_xpose)."
        ),
    )
    p_cg.add_argument(
        "--epilogue",
        type=str,
        default=None,
        help=(
            "Mode for `norm_quant` (rmsnorm_quant|rmsnorm_fwht_quant|swiglu_quant|silu_quant|fwht128_quant|fwht128_quant_s4|kronecker_fwht_quant|flatquant_kron_quant|layernorm_quant|residual_bias_cast|rhad256_quant|rowstats_regcache|gated_attn_sigmoid|mhc_sinkhorn_mix|attn_res_depth|mtp_fuse_hidden_embed|ue8m7_to_row_i8), "
            "`moe_route` (topk_softmax|topk_sigmoid|topk_bias_zero_expert|route_dedup_ballot), or `trellis_dp` (prmt_fp32|vabsdiff4_int)."
        ),
    )
    p_cg.add_argument(
        "--out-epilogue",
        type=str,
        default=None,
        choices=list(IMMA_S4_OUT_EPILOGUES),
        help="Output epilogue for `imma` SwapAB / `imma_s4` kernels (`plain`, `fwht128_out`, `silu_i8out`, `resadd`, `sqrelu_i8out`, `gelu_i8out`, `i8_o8`, `argmax_partial`).",
    )
    p_cg.add_argument(
        "--io-dtype",
        type=str,
        default=None,
        choices=["fp32", "i16_ue8m7", "i8_ue8m7"],
        help="Residual/I/O precision (`fp32`, Pure-INT 15-bit `i16_ue8m7` [2.016 B/el], or Pure-INT 7-bit `i8_ue8m7` [1.016 B/el]).",
    )
    p_cg.add_argument(
        "--part-dtype",
        type=str,
        default=None,
        choices=["fp32", "i16_ue8m7", "i8_ue8m7", "q15_16"],
        help="Split-K/Split-KV partial workspace dtype (`fp32`, `i16_ue8m7`, `i8_ue8m7` on SwapAB `imma`, or `q15_16` on `attn_verify` parity/IMMA).",
    )
    p_cg.add_argument(
        "--kv-pack",
        type=str,
        default=None,
        choices=["planar", "paged_4k"],
        help="KV cache packing for `attn_decode`: `planar` (separate arrays) or `paged_4k` (4 KiB-aligned single-DMA slot pages).",
    )
    p_cg.add_argument("--page-tokens", type=int, default=None, help="Tokens per 4 KiB page for `attn_decode --kv-pack paged_4k` (4, 8, 16, 32, 64, or 128).")
    p_cg.add_argument(
        "--scale-fmt",
        type=str,
        default=None,
        choices=["ue8m7", "ue5m3", "f16", "e8m0"],
        help="KV block scale format for `attn_decode` and `norm_quant/qknorm_rope_kvstore`: `ue8m7`, `ue5m3` (1B ceil), `f16`, or `e8m0`.",
    )
    p_cg.add_argument(
        "--fast-exp",
        type=str,
        default=None,
        choices=["hw_ex2", "cody_waite"],
        help="Softmax exp implementation for `attn_decode`: `hw_ex2` (`__expf`) or `cody_waite` (0 MUFU.EX2 Horner FFMA).",
    )
    p_cg.add_argument(
        "--anti-licm",
        action="store_true",
        help="Enable KB Anti-LICM register pin barrier (`pin_reg_anti_hoist`) on SwapAB `imma` kernels.",
    )
    p_cg.add_argument(
        "--mma-throughput",
        type=str,
        default=None,
        choices=["auto", "on", "off"],
        help="CUDA 13.x+ `#pragma nv_mma_throughput` (PTX `.pragma \"mma_throughput\"`) scheduling control: `auto` (default on MMA ops: ptxas+audit A/B probe, adopt only if 0-spill & improved SASS), `on` (force guarded pragma), or `off`.",
    )
    p_cg.add_argument("--group-m", type=int, default=None, help="L2 CTA swizzle strip height GROUP_M for `imma` SwapAB (1..32; default: 8).")
    p_cg.add_argument("--states", type=int, default=None, help="State count for `trellis_dp` (16, 32, or 64; default: 64).")
    p_cg.add_argument("--steps", type=int, default=None, help="Step count per tile for `trellis_dp` (4..64; default: 32).")
    p_cg.add_argument("-M", "--m-dim", dest="m_dim", type=int, default=None, help="Optional problem M / n_tokens / n_rows dimension.")
    p_cg.add_argument("-N", "--n-dim", dest="n_dim", type=int, default=None, help="Optional problem N / n_experts / vocab_size dimension.")
    p_cg.add_argument("-K", "--k-dim", dest="k_dim", type=int, default=None, help="Optional problem K / hidden D / seq_len dimension.")
    p_cg.add_argument("--head-dim", type=int, default=None, help="Head dimension for `attn_decode` (64, 128, 256, or 512; default: 128).")
    p_cg.add_argument("--top-k", type=int, default=None, help="Top-K active experts for `moe_route` (1..8; default: 2).")
    p_cg.add_argument("--max-regs", type=int, default=None, help="Hard per-thread register ceiling.")
    p_cg.add_argument("--threads", type=int, default=None, help="Force CTA thread count (multiple of 32).")
    p_cg.add_argument("--max-smem-kb", type=float, default=None, help="Hard per-CTA SMEM cap in KiB (includes hardware reserved SMEM).")
    p_cg.add_argument("--min-ctas", type=int, default=None, help="Minimum co-resident CTAs per SM required.")
    p_cg.add_argument("--name", type=str, default=None, help="Custom `__global__` kernel symbol name (default: `k_<rung>_<op>_<mode>`).")
    p_cg.add_argument("-o", "--out", type=Path, default=None, help="Write generated `.cu`/`.cuh` kernel to this path.")
    p_cg.add_argument("--quants", type=str, default=None, help="Comma-separated quant modes to generate & verify in parallel batch mode (e.g. `iq4_nl,iq4_xs,q2_k`).")
    p_cg.add_argument("--out-dir", type=Path, default=None, help="Output directory for `--quants` batch mode (`<out_dir>/<op>_<quant>.cu`).")
    p_cg.add_argument("-j", "--jobs", type=int, default=None, help="Parallel worker count for `--quants` batch mode (auto-balances inner GPU_TRIAGE_JOBS).")
    p_cg.add_argument("--fail-fast", action="store_true", default=None, help="Early exit on first failed quant in `--quants` batch mode (also via GPU_TRIAGE_FAIL_FAST=1).")
    p_cg.add_argument("--shared-header", type=Path, default=None, help="Idempotently emit/merge ONLY used `__device__ __forceinline__` helpers into this project-local `.cuh` header and `#include` it from `-o` (0 clones, 0 dead helpers, 0 CALL overhead across multi-kernel projects).")
    p_cg.add_argument("--emit-bench", type=Path, default=None, help="Also emit a standalone cold-DRAM PRNG benchmark + CPU FP64 parity + `--plant-fault` harness `.cu`.")
    p_cg.add_argument("--json-out", type=Path, default=None, help="Write structured codegen verification report JSON to this path.")
    p_cg.add_argument("--backend", choices=_BACKEND_CHOICES, default="auto", help="Codegen backend from `config/backends.toml` (default: auto).")
    p_cg.add_argument("--include-mode", action="store_true", help="Emit `#include` referencing `templates/backends/cuda/` instead of single-file standalone output.")
    p_cg.add_argument("--no-verify", action="store_true", help="Skip closed-loop ptxas/faial/audit/hygiene verification (fast dry-run).")
    p_cg.add_argument("--max-candidates", type=int, default=3, help="Max ranked Policy candidates to attempt during `--verify` (default: 3).")
    p_cg.add_argument("--experimental-capmerc-e0m3", action="store_true", help="Emit opt-in E0M3 uniform-INT4 verifier note on `rung_isa/omma_sf_nvfp4` (`scale_vec::4X`, sm_120a/sm_121a only; fails closed on scale_vec::2X and sm_107).")
    p_cg.add_argument("--fusion-level", type=str, default=None, choices=["L0", "L1", "L2"], help="Multi-level fusion orchestrator tier for `--emit-bundle`: L0 (standalone), L1 (epilogue/pre-op), L2 (graph-autonomous + PDL on sm_90a+).")
    p_cg.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=_PROFILE_CHOICES,
        help="Optional engine profile preset for `--emit-bundle` ensuring all profile-required roles are emitted.",
    )
    p_cg.add_argument("--include-training", action="store_true", help="Include training backward and optimizer roles in `--emit-bundle`.")
    p_cg.add_argument("--include-vision", action="store_true", help="Include vision/multimodal roles in `--emit-bundle`.")
    p_cg.add_argument("--include-requant", action="store_true", help="Include all 12 streaming GPU requant runtime roles (`cg_requant_exec.c`) in `--emit-bundle`.")
    p_cg.add_argument("--model-traits", type=str, default=None, help="Comma-separated capability traits for `--emit-bundle` (act=,attn=,recur=,moe=,rot=,norm=,resid=,resid_arch=,memory=,decode_mode=,weight_quant=,kv_codec=).")
    p_cg.add_argument("--weight-quants", type=str, default=None, help="Comma-separated heterogeneous weight codecs for mixed-bpw `--emit-bundle` (e.g. `fq2,int4_g128,fp8_e4m3_b128`).")
    p_cg.add_argument(
        "--rungs",
        type=str,
        default=None,
        help="Multi-rung portable bundle target list for `--emit-bundle`: `all` (all 9 rungs incl. r0b_volta/r2_ampere_dc; `all_ext` kept as alias), or comma-separated subset (emits `common/ + rungs/<rung>/ + CMakeLists.txt`).",
    )
    p_cg.add_argument(
        "--variants",
        type=str,
        default="1",
        choices=["1", "regime"],
        help="Multi-rung variant emission mode for `--emit-bundle --rungs`: `1` (single best variant/role) or `regime` (up to 6 orthogonal regime variants per role).",
    )
    p_cg.add_argument(
        "--deep-verify",
        action="store_true",
        help="Enforce full hygiene + audit + faial verification on multi-rung bundles (CLI default unless `--fast-verify` or `--no-verify` is passed).",
    )
    p_cg.add_argument(
        "--fast-verify",
        action="store_true",
        help="Run ptxas-only verification on multi-rung bundles (marks manifest `fast_verify_only=true`; rejected by `bundle-verify --strict`).",
    )
    p_cg.add_argument("--emit-py-demo", action="store_true", help="Emit isolated optional stdlib `ctypes` demo bindings into `<bundle_dir>/bindings/python/` (OFF by default).")
    p_cg.add_argument("--emit-bundle", type=Path, default=None, help="Emit a complete capability-gated kernel bundle + `bundle_manifest.json` into this directory.")
    p_cg.add_argument("--json", dest="as_json", action="store_true", help="Print JSON report to stdout.")
    p_cg.add_argument("--full", action="store_true")

    p_bv = sub.add_parser(
        "bundle-verify",
        help="Fail-closed verifier for portable `cg_bundle_v2` multi-rung bundles (schema, C ABI parity via tree-sitter-cuda, capability DAG, portability, optional cubin ELF symbols).",
    )
    p_bv.add_argument("bundle_dir", type=Path, help="Path to emitted multi-rung bundle directory containing `bundle_manifest.json`.")
    p_bv.add_argument("--backend", choices=_BACKEND_CHOICES, default="auto", help="Codegen backend from `config/backends.toml` (default: auto).")
    p_bv.add_argument("--no-strict", action="store_true", help="Allow unverified / `--fast-verify` bundles (still checks schema, C ABI parity, capability DAG, and portability).")
    p_bv.add_argument("--check-fatbins", action="store_true", help="Verify every manifest variant symbol is exported in compiled `rungs/<rung>/*.cubin` ELF binaries via `cuobjdump`.")
    p_bv.add_argument("--rung", type=str, default=None, help="Restrict `--check-fatbins` ELF symbol verification to one built target rung (e.g. `r2b_ada`).")
    p_bv.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=_PROFILE_CHOICES,
        help="Optional fail-closed engine completeness profile gate (domain capability checklist).",
    )
    p_bv.add_argument("--json", dest="as_json", action="store_true", help="Print JSON report to stdout.")
    p_bv.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None, help="Write structured verification JSON report to this path.")
    p_bv.add_argument("--full", action="store_true")

    p_ba = sub.add_parser(
        "bundle-autotune",
        help="Mirrored AB..F / F..BA variant selector & `table_sha256`-keyed cache bridge for portable CUDA bundles.",
    )
    p_ba.add_argument("bundle_dir", type=Path, help="Path to emitted multi-rung bundle directory containing `bundle_manifest.json`.")
    p_ba.add_argument("--rung", type=str, default=None, help="Target rung ID (defaults to host-matched or manifest default).")
    p_ba.add_argument("--rounds", type=int, default=2, help="Mirrored AB..F/F..BA round count (default: 2).")
    p_ba.add_argument("-M", "--m-dim", dest="m_dim", type=int, default=128, help="Workload M dimension for cold fallback & cache key.")
    p_ba.add_argument("-N", "--n-dim", dest="n_dim", type=int, default=4096, help="Workload N dimension for cold fallback & cache key.")
    p_ba.add_argument("-K", "--k-dim", dest="k_dim", type=int, default=4096, help="Workload K dimension for cold fallback & cache key.")
    p_ba.add_argument("--sm-count", type=int, default=None, help="Override GPU SM count for cold fallback & cache key.")
    p_ba.add_argument("--cache", type=Path, default=None, help="Optional cache JSON path (default: `<bundle_dir>/autotune_cache.json`).")
    p_ba.add_argument("--regime-sweep", action="store_true", help="Sweep M in (1, 16, 64, 128, 512) for multi-regime roles reusing compiled cubins.")
    p_ba.add_argument("--dry-run", action="store_true", help="Compute schedule & cold fallback without writing cache.")
    p_ba.add_argument("--json", dest="as_json", action="store_true", help="Print JSON report to stdout.")
    p_ba.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None, help="Write structured autotune JSON report to this path.")
    p_ba.add_argument("--full", action="store_true")

    p_bb = sub.add_parser(
        "bundle-build",
        help="Turnkey multi-rung builder: compiles C11 `libcg_runtime.{so,a}` and `.fatbin`/`.cubin` binaries across all emitted rungs (host nvcc + Docker legacy/modern).",
    )
    p_bb.add_argument("bundle_dir", type=Path, help="Path to emitted multi-rung bundle directory containing `bundle_manifest.json`.")
    p_bb.add_argument("--backend", choices=_BACKEND_CHOICES, default="auto", help="Codegen backend from `config/backends.toml` (default: auto).")
    p_bb.add_argument("--rungs", type=str, default="all", help="Comma-separated emitted rung subset or `all` (default: all).")
    p_bb.add_argument("--cubin-only", action="store_true", help="Emit `.cubin` instead of `.fatbin` (cubin + PTX).")
    p_bb.add_argument("--no-runtime", action="store_true", help="Skip building pure-C11 `libcg_runtime.{so,a}`.")
    p_bb.add_argument("--runtime-build-dir", type=Path, default=None, help="Optional CMake build directory for `libcg_runtime` (default: `<bundle_dir>/build_runtime`).")
    p_bb.add_argument("-j", "--jobs", type=int, default=None, help="Parallel compile workers (default: auto).")
    p_bb.add_argument("--docker-modern", action="store_true", help="Force Docker modern CUDA container instead of host nvcc.")
    p_bb.add_argument("--no-auto-build", action="store_true", help="Fail closed if required Docker CUDA image is missing.")
    p_bb.add_argument("--docker-reuse", choices=["pool", "session", "none"], default=None, help="Container reuse mode (default: pool).")
    p_bb.add_argument("--json", dest="as_json", action="store_true", help="Print JSON report to stdout.")
    p_bb.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None, help="Write structured build JSON report to this path.")
    p_bb.add_argument("--full", action="store_true")

    p_rp = sub.add_parser(
        "requant-plan",
        help="Run the non-additive R-D/EAR/TOPS mixed-bpw planner across tensor candidates.",
    )
    p_rp.add_argument("--input", type=Path, default=None, help="Optional JSON file describing tensor codec cost candidates and planner settings.")
    p_rp.add_argument("--target-bytes", type=int, default=0, help="Target VRAM byte budget (0 disables byte cap).")
    p_rp.add_argument("--target-ear-floor", type=float, default=0.0, help="Target end-to-end EAR floor in [0, 1].")
    p_rp.add_argument("--max-cvar10-tv", type=float, default=1.0, help="Maximum CVaR10 TV tail budget.")
    p_rp.add_argument("--prefer-asymmetric", action="store_true", help="Apply asymmetric codec priority multiplier.")
    p_rp.add_argument("--enforce-tops-floor", action="store_true", help="Filter codecs below [plan_tops_floors] TOPS/GBs thresholds.")
    p_rp.add_argument("--json", dest="as_json", action="store_true", help="Print JSON plan to stdout.")
    p_rp.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None, help="Write planner JSON output to this path.")
    p_rp.add_argument("--full", action="store_true")

    p_br = sub.add_parser(
        "bundle-requant",
        help="Classify a codec requantization edge via SSoT 7-class rules and enforce fail-closed policy guards.",
    )
    p_br.add_argument("--src-codec", required=True, help="Source weight codec name or numeric codec_id.")
    p_br.add_argument("--dst-codec", required=True, help="Destination weight codec name or numeric codec_id.")
    p_br.add_argument("--src-basis", default=None, help="Source rotation basis name/id (defaults to codec required_basis).")
    p_br.add_argument("--dst-basis", default=None, help="Destination rotation basis name/id (defaults to codec required_basis).")
    p_br.add_argument("--src-layout", default="DEFAULT", help="Source tensor layout name/id.")
    p_br.add_argument("--dst-layout", default="DEFAULT", help="Destination tensor layout name/id.")
    p_br.add_argument("--svd-rank", type=int, default=0, help="Optional low-rank SVD residual rank (>= 0).")
    p_br.add_argument("--allow-lossy", action="store_true", help="Permit LOSSY_TRANSCODE edges.")
    p_br.add_argument("--allow-upquant", action="store_true", help="Permit REDUNDANT_UPQUANT edges.")
    p_br.add_argument("--hessian", type=Path, default=None, help="Optional Hessian path satisfying needs_hessian=1.")
    p_br.add_argument("--data-free", action="store_true", help="Acknowledge data-free fallback when needs_hessian=1.")
    p_br.add_argument("--preserve-scale-zp", action="store_true", help="Preserve (scale, zero_point) verbatim on idempotent copy.")
    p_br.add_argument("--bit-exact-int8", action="store_true", help="Request CG_REQUANT_BIT_EXACT_INT8 certification on w8a8 repack.")
    p_br.add_argument("--json", dest="as_json", action="store_true", help="Print JSON result to stdout.")
    p_br.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None, help="Write JSON result to this path.")
    p_br.add_argument("--full", action="store_true")


    # ---- Intel Arc / Xe profiling subcommands (full CUDA parity) ----
    p_xec = sub.add_parser("xe-env-check", help="Check Intel Arc/Xe GPU clocks, ReBAR, i915 PMU, xpu-smi, VTune/ocloc toolchain.")
    p_xec.add_argument("--json", dest="as_json", action="store_true")
    p_xec.add_argument("--json-out", type=Path, default=None)
    p_xec.add_argument("--full", action="store_true")

    p_xt = sub.add_parser("xe-trace", help="Capture 1..N clock-locked Intel Xe / OpenCL CPU traces (unitrace/vtune/pmu/cliloader) emitting native `kind=xe_trace` JSON.")
    p_xt.add_argument("--profiler", choices=["auto", "unitrace", "vtune", "pmu", "cliloader"], default="auto")
    p_xt.add_argument("--clocks", type=int, default=None, help="Lock Intel Arc GT clocks (MHz) via sysfs.")
    p_xt.add_argument("--best-of", type=int, default=1)
    p_xt.add_argument("--max-cv", type=float, default=None)
    p_xt.add_argument("--rounds", type=int, default=None)
    p_xt.add_argument("--interval-ms", type=int, default=50)
    p_xt.add_argument("-o", "--out-dir", type=Path, default=None)
    p_xt.add_argument("--json-out", type=Path, default=None)
    p_xt.add_argument("--timeout", type=int, default=300)
    p_xt.add_argument("--json", dest="as_json", action="store_true")
    p_xt.add_argument("--full", action="store_true")
    p_xt.add_argument("cmd_argv", nargs=argparse.REMAINDER)

    p_xh = sub.add_parser("xe-hotspots", help="Run Intel VTune gpu-hotspots (EU Active/Stalled/Idle, XMX, SLM, BW) emitting native `kind=xe_hotspots` JSON.")
    p_xh.add_argument("--mode", choices=["overview", "global-local-accesses", "instruction-count"], default="overview")
    p_xh.add_argument("--profiler", choices=["auto", "unitrace", "vtune"], default="auto")
    p_xh.add_argument("-g", "--group", dest="metric_group", default="ComputeBasic")
    p_xh.add_argument("--clocks", type=int, default=None)
    p_xh.add_argument("-o", "--out-dir", type=Path, default=None)
    p_xh.add_argument("--json-out", type=Path, default=None)
    p_xh.add_argument("--timeout", type=int, default=360)
    p_xh.add_argument("--json", dest="as_json", action="store_true")
    p_xh.add_argument("--full", action="store_true")
    p_xh.add_argument("cmd_argv", nargs=argparse.REMAINDER)

    p_xa = sub.add_parser("xe-audit", help="Audit Intel Xe ISA dumps + SYCL/Vulkan sources emitting native `kind=xe_audit` JSON for `triage`.")
    p_xa.add_argument("--dump-dir", type=Path, default=None)
    p_xa.add_argument("--src-dir", type=Path, action="append", default=[])
    p_xa.add_argument("--ban-regex", type=str, default=None)
    p_xa.add_argument("--no-alchemist", action="store_true", help="Disable Alchemist DG2 FP64 check.")
    p_xa.add_argument("--backend", choices=["auto", "sycl", "l0", "ocl", "vulkan", "mesa"], default="auto")
    p_xa.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None)
    p_xa.add_argument("--json", dest="as_json", action="store_true")
    p_xa.add_argument("--full", action="store_true")
    p_xa.add_argument("cmd_argv", nargs=argparse.REMAINDER)

    p_xii = sub.add_parser("xe-isa-inspect", help="Inspect Intel Xe ISA (IGC .asm or Mesa ANV INTEL_DEBUG=cs) by kernel regex / grep.")
    p_xii.add_argument("--dump-dir", type=Path, default=None)
    p_xii.add_argument("--kernel", type=str, default=None)
    p_xii.add_argument("--grep", type=str, default=None)
    p_xii.add_argument("--context", type=int, default=2)
    p_xii.add_argument("--resources-only", action="store_true")
    p_xii.add_argument("--backend", choices=["auto", "sycl", "l0", "ocl", "vulkan", "mesa"], default="auto")
    p_xii.add_argument("--json-out", type=Path, default=None)
    p_xii.add_argument("--json", dest="as_json", action="store_true")
    p_xii.add_argument("--full", action="store_true")
    p_xii.add_argument("cmd_argv", nargs=argparse.REMAINDER)

    p_xiv = sub.add_parser("xe-isa-verify", help="Fail-closed declarative Intel Xe ISA verifier (zero_spill, no_private_mem, no_d16_slm, no_xmx_d32x8t_slm, no_store_ugm_wt_uc, no_fence_ugm_evict, dpas, dpasw, dpas_int8, dpas_int4, dp4a, no_dp4a_without_dpas, no_fp64, simd8_xmx, simd16, grf128, no_byte_slm, no_int32_mul_emul, low_swsb_sync, no_system_atomic_or).")
    p_xiv.add_argument("--dump-dir", type=Path, default=None)
    p_xiv.add_argument("--expect", nargs="+", required=True)
    p_xiv.add_argument("--kernel", type=str, default=None)
    p_xiv.add_argument("--backend", choices=["auto", "sycl", "l0", "ocl", "vulkan", "mesa"], default="auto")
    p_xiv.add_argument("--json-out", type=Path, default=None)
    p_xiv.add_argument("--json", dest="as_json", action="store_true")
    p_xiv.add_argument("--full", action="store_true")
    p_xiv.add_argument("cmd_argv", nargs=argparse.REMAINDER)

    p_xom = sub.add_parser("xe-ocloc-matrix", help="Cross-arch Intel Xe AOT spill/GRF/SLM/occupancy matrix (profiles: all|dgpu|igpu|full) — full parity with `ptxas-matrix`.")
    p_xom.add_argument("target", type=Path)
    p_xom.add_argument("--archs", type=str, default=None, help="Profile (`all`, `dgpu`, `igpu`, `full`) or comma-separated Xe arch list (default: all = acm-g10,mtl-h,arl-h,lnl-m,bmg-g21,ptl-h).")
    p_xom.add_argument("--opt", "--options", dest="opt", action="append", default=[])
    p_xom.add_argument("--max-grf", type=int, default=None, help="Fail rung if any kernel exceeds this GRF count (parity with `ptxas-matrix --max-regs`).")
    p_xom.add_argument("--wg-threads", type=int, default=256, help="Work-group size for occupancy prediction (default: 256).")
    p_xom.add_argument("--allow-private-mem", action="store_true", help="Do not fail rung on private_size > 0.")
    p_xom.add_argument("--allow-indirect-grf", action="store_true", help="Do not fail rung on indirect GRF r[a0.*] indexing.")
    p_xom.add_argument("--jobs", type=int, default=None, help="Parallel compile workers (default: min(4, len(archs))).")
    p_xom.add_argument("--timeout", type=int, default=180)
    p_xom.add_argument("--json-out", type=Path, default=None)
    p_xom.add_argument("--json", dest="as_json", action="store_true")
    p_xom.add_argument("--full", action="store_true")

    p_xp = sub.add_parser("xe-predict", help="Offline Intel Xe cross-rung GRF/spill/SLM/occupancy/ISA predictor for cross-platform codegen.")
    p_xp.add_argument("--live-bytes-per-lane", type=int, default=0, help="Live register footprint per lane in bytes (e.g. 400 for 100 FP32 accumulators).")
    p_xp.add_argument("--simd", type=int, default=16, help="Subgroup width (8 or 16, default: 16).")
    p_xp.add_argument("--slm", type=int, default=0, help="SLM bytes per work-group (default: 0).")
    p_xp.add_argument("--wg-threads", type=int, default=256, help="Work-group threads (default: 256).")
    p_xp.add_argument("--archs", type=str, default="all", help="Profile (`all`, `dgpu`, `igpu`, `full`) or CSV arch list.")
    p_xp.add_argument("--allow-large-grf", action="store_true", help="Allow 256-GRF mode on Xe1/Xe2/PVC rungs.")
    p_xp.add_argument("--headroom-grfs", type=int, default=16, help="Compiler address/temp GRF headroom (default: 16).")
    p_xp.add_argument("--needs-xmx", action="store_true", help="Flag non-XMX iGPUs (Xe-LPG mtl/arl-s) as DP4a fallback.")
    p_xp.add_argument("--needs-block2d", action="store_true", help="Fail rungs without hardware load/store_block2d.")
    p_xp.add_argument("--needs-fp64", action="store_true", help="Fail rungs without native FP64 (acm-g10/g11).")
    p_xp.add_argument("--caps-only", action="store_true", help="Dump authoritative XE_HW_CAPS table for selected rungs.")
    p_xp.add_argument("--json-out", type=Path, default=None)
    p_xp.add_argument("--json", dest="as_json", action="store_true")
    p_xp.add_argument("--full", action="store_true")

    p_xs = sub.add_parser("xe-sanitize", help="Run target with Oclgrind, icpx DeviceSanitizer (ASan/MSan/TSan), cliloader, Level Zero, or Vulkan validation layers.")
    p_xs.add_argument("--backend", choices=["auto", "sycl", "l0", "vulkan", "oclgrind", "icpx-asan", "icpx-msan", "icpx-tsan", "cliloader"], default="auto")
    p_xs.add_argument("--prefer-docker", action="store_true")
    p_xs.add_argument("--timeout", type=int, default=180)
    p_xs.add_argument("--json-out", type=Path, default=None)
    p_xs.add_argument("--json", dest="as_json", action="store_true")
    p_xs.add_argument("--full", action="store_true")
    p_xs.add_argument("cmd_argv", nargs=argparse.REMAINDER)

    p_xf = sub.add_parser("xe-faial", help="Formal static OpenCL DRF, barrier-divergence, SLM bank-conflict (16-bank Xe), and global UA verification via Faial.")
    p_xf.add_argument("target", type=Path)
    p_xf.add_argument("--arch", type=str, default="auto", help="Intel Xe or x86 CPU arch (auto|acm-g10|bmg-g21|lnl-m|ptl-h|avx2|avx512|znver3|znver4|znver5|cpu).")
    p_xf.add_argument("--mode", choices=["drf", "sync", "bc", "ua", "cost", "all"], default="all")
    p_xf.add_argument("-b", "--local-size", "--block-dim", dest="local_size", type=str, default=None)
    p_xf.add_argument("-g", "--grid-dim", type=str, default=None)
    p_xf.add_argument("--kernel", type=str, default=None)
    p_xf.add_argument("-I", "--include-dir", action="append", type=Path, default=[])
    p_xf.add_argument("-D", "--define", action="append", default=[])
    p_xf.add_argument("-p", "--param", action="append", default=[])
    p_xf.add_argument("--strict-cost", action="store_true")
    p_xf.add_argument("--allow-cost-warnings", action="store_true")
    p_xf.add_argument("--ua-overfetch-ratio", type=float, default=None)
    p_xf.add_argument("--timeout", type=int, default=45)
    p_xf.add_argument("--z3-timeout-ms", type=int, default=15000)
    p_xf.add_argument("--docker-reuse", choices=["pool", "session", "none"], default=None)
    p_xf.add_argument("--no-auto-build", action="store_true")
    p_xf.add_argument("--jobs", type=int, default=None)
    p_xf.add_argument("--fail-fast", action="store_true")
    p_xf.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None)
    p_xf.add_argument("--json", dest="as_json", action="store_true")
    p_xf.add_argument("--full", action="store_true")

    p_xsc = sub.add_parser("xe-sync-check", help="Static OpenCL/SPIR-V barrier-divergence, split-barrier pairing, subgroup uniformity & spirv-val gate.")
    p_xsc.add_argument("target", type=Path)
    p_xsc.add_argument("-I", "--include-dir", action="append", type=Path, default=[])
    p_xsc.add_argument("-D", "--define", action="append", default=[])
    p_xsc.add_argument("--cl-std", type=str, default=None)
    p_xsc.add_argument("--kernel", type=str, default=None)
    p_xsc.add_argument("--strict-subgroup", action="store_true")
    p_xsc.add_argument("--prefer-docker", action="store_true")
    p_xsc.add_argument("--timeout", type=int, default=60)
    p_xsc.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None)
    p_xsc.add_argument("--json", dest="as_json", action="store_true")
    p_xsc.add_argument("--full", action="store_true")

    p_xcm = sub.add_parser("xe-cpu-matrix", help="Cross-arch Intel & AMD x86_64 OpenCL (`.cl`/`.spv`) or C/C++ (`.c`/`.cpp`) + objdump + llvm-mca matrix.")
    p_xcm.add_argument("target", type=Path)
    p_xcm.add_argument("--archs", type=str, default=None, help="Profile (`default`, `all`, `client`, `server`, `intel_client`, `intel_server`, `amd_client`, `amd_server`, `amd`, `amd_avx2`, `amd_avx512`, `all_x86`) or CSV x86 CPU rungs.")
    p_xcm.add_argument("--opt", "--options", dest="opt", type=str, default="")
    p_xcm.add_argument("--compiler", choices=["auto", "clang++", "g++"], default="auto", help="C/C++ compiler for `.c`/`.cpp` targets (default: auto).")
    p_xcm.add_argument("--no-mca", action="store_true")
    p_xcm.add_argument("--max-stack-bytes", type=int, default=None)
    p_xcm.add_argument("--forbid-scalar-fallback", action="store_true")
    p_xcm.add_argument("--prefer-docker", action="store_true")
    p_xcm.add_argument("--jobs", type=int, default=None)
    p_xcm.add_argument("--timeout", type=int, default=None)
    p_xcm.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None)
    p_xcm.add_argument("--json", dest="as_json", action="store_true")
    p_xcm.add_argument("--full", action="store_true")

    p_xca = sub.add_parser("xe-cpu-audit", help="Audit Intel & AMD x86_64 OpenCL/C++ CPU ISA (spills, scalar fallback, gathers, div storms, double-pumped Zen4 AVX-512, Zen1/2 BMI2 pdep/pext, scalar libm, missed VNNI).")
    p_xca.add_argument("target", type=Path)
    p_xca.add_argument("--arch", type=str, default="avx2", help="Target CPU rung (e.g. avx2, avx512, spr, znver1..znver5_mobile).")
    p_xca.add_argument("--kernel", type=str, default=None)
    p_xca.add_argument("--opt", "--options", dest="opt", type=str, default="")
    p_xca.add_argument("--compiler", choices=["auto", "clang++", "g++"], default="auto", help="C/C++ compiler for `.c`/`.cpp` targets (default: auto).")
    p_xca.add_argument("--prefer-docker", action="store_true")
    p_xca.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None)
    p_xca.add_argument("--json", dest="as_json", action="store_true")
    p_xca.add_argument("--full", action="store_true")

    p_xcv = sub.add_parser("xe-cpu-isa-verify", help="Fail-closed declarative Intel/AMD x86_64 OpenCL/C++ CPU ISA gate verifier (`config/intel_cpu/isa_gates.toml`).")
    p_xcv.add_argument("target", type=Path)
    p_xcv.add_argument("--expect", nargs="+", required=True)
    p_xcv.add_argument("--arch", type=str, default="avx2", help="Target CPU rung (e.g. avx2, avx512, spr, znver1..znver5_mobile).")
    p_xcv.add_argument("--kernel", type=str, default=None)
    p_xcv.add_argument("--opt", "--options", dest="opt", type=str, default="")
    p_xcv.add_argument("--compiler", choices=["auto", "clang++", "g++"], default="auto", help="C/C++ compiler for `.c`/`.cpp` targets (default: auto).")
    p_xcv.add_argument("--prefer-docker", action="store_true")
    p_xcv.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None)
    p_xcv.add_argument("--json", dest="as_json", action="store_true")
    p_xcv.add_argument("--full", action="store_true")

    p_xgt = sub.add_parser("xe-gtpin", help="Intel GTPin per-instruction EU profiler (`simdprof`/`latency`/`slm_bc`) with host->docker fallback.")
    p_xgt.add_argument("--tool", choices=["simdprof", "latency", "slm_bc"], default="simdprof")
    p_xgt.add_argument("--kernel", type=str, default=None)
    p_xgt.add_argument("--clocks", type=int, default=None)
    p_xgt.add_argument("--prefer-docker", action="store_true")
    p_xgt.add_argument("--timeout", type=int, default=None)
    p_xgt.add_argument("--out", "--json-out", dest="json_out", type=Path, default=None)
    p_xgt.add_argument("--json", dest="as_json", action="store_true")
    p_xgt.add_argument("--full", action="store_true")
    p_xgt.add_argument("cmd_argv", nargs=argparse.REMAINDER)

    return ap

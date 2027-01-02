"""Intel Xe `xe-audit` orchestrator driven by `config/xe/audit_checks.toml`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..common import atomic_write_json
from ..config_loader import load_xe_audit_checks_cfg
from .asm_parser import collect_xe_isa
from .source_scanner import scan_xe_sources

_AUDIT_CFG = load_xe_audit_checks_cfg()
_ISA_CHECK_SPECS: tuple[dict[str, Any], ...] = tuple(dict(c) for c in (_AUDIT_CFG.get("isa_checks") or ()))
_ISA_CHECK_BY_ID: dict[str, dict[str, Any]] = {str(c["id"]): c for c in _ISA_CHECK_SPECS}


def _populate_extra_fields(entry: dict[str, Any], k: dict[str, Any], extra_specs: list[str]) -> None:
    for spec in extra_specs:
        parts = spec.split(":")
        src_key = parts[0]
        dst_key = parts[1] if len(parts) >= 2 and parts[1] != "int0" else src_key
        as_int0 = (parts[-1] == "int0")
        entry[dst_key] = int(k.get(src_key) or 0) if as_int0 else k.get(src_key)


def xe_audit(
    *,
    dump_dir: Path | None = None,
    src_dirs: list[Path] | None = None,
    cmd_argv: list[str] | None = None,
    ban_regex: str | None = None,
    target_alchemist: bool = True,
    backend: str = "auto",
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Full Intel Xe binary/ISA + SYCL/Vulkan source audit emitting canonical `kind=xe_audit` JSON for `triage`."""
    spills: list[dict[str, Any]] = []
    smem_bw_warns: list[dict[str, Any]] = []
    sfu_warns: list[dict[str, Any]] = []
    coissue_hints: list[dict[str, Any]] = []
    buckets: dict[str, list[dict[str, Any]]] = {str(c["id"]): [] for c in _ISA_CHECK_SPECS}
    isa_kernels: list[dict[str, Any]] = []
    used_dir: str | None = None

    if dump_dir or cmd_argv:
        audit_arch = None if target_alchemist else "bmg-g21"
        work_dir, kernels = collect_xe_isa(dump_dir=dump_dir, cmd_argv=cmd_argv, backend=backend, arch=audit_arch)
        used_dir = str(work_dir)
        dpas_spill_advice = str((_ISA_CHECK_BY_ID.get("dpas_spill_try_dpasw") or {}).get("advice") or "")
        swsb_advice = str((_ISA_CHECK_BY_ID.get("swsb_stall") or {}).get("advice") or "")
        for k in kernels:
            disp = k.get("display_name") or k["kernel"]
            isa_kernels.append({key: val for key, val in k.items() if key != "raw_lines"})
            if (k.get("spills") or 0) > 0:
                stack_b = int(k.get("spill_mem_bytes") or (k["spills"] * 32))
                priv_b = int(k.get("private_mem_bytes") or 0)
                spills.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "stack": stack_b,
                    "local": priv_b if priv_b > 0 else stack_b,
                    "reg": k.get("grf") or 0,
                    "stack_frame_bytes": stack_b,
                    "private_mem_bytes": priv_b,
                    "spill_stores": k["spills"],
                    "spill_loads": k.get("fills") or k["spills"],
                    "simd": k.get("simd"),
                    "grf": k.get("grf"),
                })
                if (k.get("dpas") or 0) > 0 and (k.get("dpasw") or 0) == 0 and int(k.get("grf") or 0) == 128:
                    buckets["dpas_spill_try_dpasw"].append({
                        "symbol": k["kernel"],
                        "display_name": disp,
                        "spill_bytes": stack_b,
                        "dpas_ops": int(k["dpas"]),
                        "grf": 128,
                        "simd": k.get("simd"),
                        "advice": dpas_spill_advice,
                    })
            if (k.get("byte_slm_ops") or 0) > 0:
                smem_bw_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "lds_byte_ops": k["byte_slm_ops"],
                    "sts_byte_ops": 0,
                    "advice": "Replace byte-wide SLM loads/stores (536 GB/s) with packed uint/uint4 vector SLM ops (2530 GB/s; 4.7x faster on Xe1).",
                })
            for spec in _ISA_CHECK_SPECS:
                if spec.get("custom_eval"):
                    continue
                if spec.get("alchemist_only") and not target_alchemist:
                    continue
                forbid_key = spec.get("forbid_truthy")
                if forbid_key and k.get(str(forbid_key)):
                    continue
                val = k.get(str(spec["field"])) or 0
                if val < int(spec.get("min_val") or 1):
                    continue
                entry: dict[str, Any] = {"symbol": k["kernel"], "display_name": disp}
                if not spec.get("omit_payload_metric"):
                    entry[str(spec.get("payload_key") or spec["field"])] = int(val)
                _populate_extra_fields(entry, k, list(spec.get("extra_fields") or ()))
                entry["advice"] = str(spec["advice"])
                buckets[str(spec["id"])].append(entry)
            if (k.get("math_sfu_ops") or 0) >= 16:
                mufu_share = round(100.0 * k["math_sfu_ops"] / max(1, int(k.get("instructions") or 1)), 2)
                sfu_warns.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "mufu_ops": k["math_sfu_ops"],
                    "mufu_breakdown": {"xe_math": k["math_sfu_ops"]},
                    "mufu_share_pct": mufu_share,
                    "scalar_f2i_i2f_ops": 0,
                    "severity": "HIGH" if mufu_share >= 10.0 else "MEDIUM",
                    "advice": "High Xe SFU (math.*, ~1.7 TFLOPS = 7.6x slower than FP32 FMA) count; evaluate FPU/half2 polynomial or TMU bilinear LUT (499 Gsamples/s, 8-bit frac).",
                })
            swsb_all = int(k.get("swsb_sync_all") or 0)
            if ((k.get("instructions") or 0) >= 32 and (k.get("swsb_sync_ratio") or 0.0) >= 0.18) or swsb_all >= 16:
                buckets["swsb_stall"].append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "swsb_sync_nops": k["swsb_sync_nops"],
                    "swsb_sync_all": swsb_all,
                    "instructions": k["instructions"],
                    "swsb_sync_ratio": k["swsb_sync_ratio"],
                    "advice": swsb_advice,
                })
            if (k.get("dpas") or 0) >= 8 and (k.get("fpu_mad_ops") or 0) == 0:
                coissue_hints.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "dpas_ops": k["dpas"],
                    "dpasw_ops": k.get("dpasw") or 0,
                    "grf": k.get("grf"),
                    "advice": "XMX loop has 0 interleaved XVE FPU mad ops: Xe1 128-GRF supports 100% free XMX+XVE co-issue up to 8 SIMD8 FMAs per dpasw.8x8 (fuse dequant/scale/bias into dpas loop, and consider dpasw to halve A-matrix GRFs).",
                })
            elif (k.get("dpas") or 0) >= 8 and (k.get("fpu_mad_ops") or 0) >= 2 and int(k.get("grf") or 0) == 256:
                coissue_hints.append({
                    "symbol": k["kernel"],
                    "display_name": disp,
                    "dpas_ops": k["dpas"],
                    "dpasw_ops": k.get("dpasw") or 0,
                    "fpu_mad_ops": k.get("fpu_mad_ops") or 0,
                    "grf": 256,
                    "advice": "256-GRF mode (4 threads/EU) degrades XMX+XVE FPU co-issue starting at 2 FMAs/dpasw (+6.1% to +27.2% at 8 FMAs), whereas 128-GRF + dpasw (8 threads/EU) hides up to 8 FMAs/dpasw at 1.001x; shrink A-tile GRFs with dpasw to stay in 128-GRF.",
                })

        spills.sort(key=lambda w: (-int(w["stack"]), -int(w["spill_stores"]), w["display_name"]))
        smem_bw_warns.sort(key=lambda w: (-int(w["lds_byte_ops"]), w["display_name"]))
        sfu_warns.sort(key=lambda w: (-int(w["mufu_ops"]), w["display_name"]))
        coissue_hints.sort(key=lambda w: (-int(w["dpas_ops"]), w["display_name"]))
        buckets["dpas_spill_try_dpasw"].sort(key=lambda w: (-int(w["spill_bytes"]), w["display_name"]))
        buckets["swsb_stall"].sort(key=lambda w: (-(int(w.get("swsb_sync_all") or 0) * 2 + int(w["swsb_sync_nops"])), w["display_name"]))
        for spec in _ISA_CHECK_SPECS:
            if spec.get("custom_eval") or spec.get("sort_enabled") is False:
                continue
            skey = str(spec.get("sort_key") or spec.get("payload_key") or spec["field"])
            buckets[str(spec["id"])].sort(key=lambda w, _sk=skey: (-int(w[_sk]), w["display_name"]))

    source_ban_hits, host_polling_loops, usm_shared_hits, fp64_src_hits, xe_src_traps = scan_xe_sources(
        src_dirs, ban_regex=ban_regex, target_alchemist=target_alchemist,
    )

    hard_fail = bool(
        spills
        or source_ban_hits
        or any(buckets[str(c["id"])] for c in _ISA_CHECK_SPECS if c.get("hard_fail"))
    )
    warn_fail = bool(
        smem_bw_warns
        or sfu_warns
        or usm_shared_hits
        or host_polling_loops
        or xe_src_traps
        or any(buckets[str(c["id"])] for c in _ISA_CHECK_SPECS if not c.get("hard_fail"))
    )

    xe_isa_sum: dict[str, Any] = {
        "kernel_count": len(isa_kernels),
        "dpas_kernels": sum(1 for k in isa_kernels if (k.get("dpas") or 0) > 0),
        "dpasw_kernels": sum(1 for k in isa_kernels if (k.get("dpasw") or 0) > 0),
        "dpas_int4_kernels": sum(1 for k in isa_kernels if (k.get("dpas_int4") or 0) > 0),
        "dpas_int8_kernels": sum(1 for k in isa_kernels if (k.get("dpas_int8") or 0) > 0),
        "dp4a_kernels": sum(1 for k in isa_kernels if (k.get("dp4a") or 0) > 0),
        "int32_mul_emul_kernels_all": sum(1 for k in isa_kernels if (k.get("int32_mul_emul_ops") or 0) > 0),
        "total_mach_ops": sum(int(k.get("int32_mul_emul_ops") or 0) for k in isa_kernels),
        "spill_kernels": len(spills),
        "slm_byte_wide_kernels": len(smem_bw_warns),
        "sfu_mufu_kernels": len(sfu_warns),
    }
    summary: dict[str, Any] = {
        "passed": not hard_fail,
        "has_warnings": warn_fail,
        "kernels": len(isa_kernels),
        "spills": len(spills),
        "dpas_kernels": xe_isa_sum["dpas_kernels"],
        "dpasw_kernels": xe_isa_sum["dpasw_kernels"],
        "dpas_int8_kernels": xe_isa_sum["dpas_int8_kernels"],
        "dpas_int4_kernels": xe_isa_sum["dpas_int4_kernels"],
        "int32_mul_emul_all": xe_isa_sum["int32_mul_emul_kernels_all"],
        "slm_byte_wide": len(smem_bw_warns),
        "sfu_mufu": len(sfu_warns),
        "usm_shared": len(usm_shared_hits),
        "source_traps": len(xe_src_traps),
        "source_ban_hits": len(source_ban_hits),
    }
    res: dict[str, Any] = {
        "kind": "xe_audit",
        "backend": "intel_xe",
        "binary": used_dir,
        "passed": not hard_fail,
        "has_warnings": warn_fail,
        "summary": summary,
        "spills": spills,
        "binary_spills": spills,
        "source_ban_hits": source_ban_hits,
        "source_fp_buffers": [],
        "host_polling_loops": host_polling_loops,
        "dead_global_kernels": [],
        "smem_byte_wide_warnings": smem_bw_warns,
        "mufu_offload_warnings": sfu_warns,
        "divergent_ldc_warnings": [],
        "half_zero_imma_k32_warnings": [],
        "xe_usm_shared_warnings": usm_shared_hits[:30],
        "xe_fp64_source_warnings": fp64_src_hits[:30],
        "xe_coissue_opportunities": coissue_hints[:30],
        "xe_source_traps": xe_src_traps[:30],
        "xe_isa_summary": xe_isa_sum,
        "warnings": [],
    }
    for spec in _ISA_CHECK_SPECS:
        rows = buckets[str(spec["id"])]
        if spec.get("isa_summary_key"):
            xe_isa_sum[str(spec["isa_summary_key"])] = len(rows)
        if spec.get("summary_key"):
            summary[str(spec["summary_key"])] = len(rows)
        limit = int(spec.get("slice_limit", 30))
        res[str(spec["result_key"])] = rows[:limit] if limit > 0 else rows

    if json_out:
        atomic_write_json(json_out, res)
    return res

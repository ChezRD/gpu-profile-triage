"""Declarative SASS verification gate: prove required instructions exist AND forbidden degradations are absent."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .docker_tool import run_cuobjdump
from .ptxas_tool import _demangle_symbols

# Each method entry supports:
#   require_any: at least one regex must match actual SASS opcode lines (ignored if empty)
#   require_all: every regex must match actual SASS opcode lines
#   forbid_any:  zero regexes may match actual SASS opcode lines (fail closed if any matches)
#   note:        short hardware explanation
SASS_METHOD_SIGNATURES: dict[str, dict[str, Any]] = {
    "cody_waite_exp2": {
        "require_any": [r"\bFADD\.RM\b", r"\bF(?:ADD|FMA)\b[^\n]*(?:0x4[bB]400000|1\.2582912e\+07|12582912)"],
        "require_all": [],
        "forbid_any": [r"\bF2I\b"],
        "note": "Magic-bias rounding (2^23+2^22 = 0x4B400000) without F2I avoids VQ_MUFU contention on Ada/Ampere.",
    },
    "aligned_vec_copy": {
        "require_any": [r"\bSTG\.E(?:\.[A-Z0-9_]+)*\.128\b", r"\bLDG\.E(?:\.[A-Z0-9_]+)*\.128\b"],
        "require_all": [],
        "forbid_any": [
            r"\bSTG\.E(?:\.[A-Z0-9_]+)*\.U16\b",
            r"\bLDG\.E(?:\.[A-Z0-9_]+)*\.U16\b",
            r"\bSTG\.E(?:\.[A-Z0-9_]+)*\.U8\b",
            r"\bLDG\.E(?:\.[A-Z0-9_]+)*\.U8\b",
        ],
        "note": "128-bit aligned global vector transfers (with any cache modifier) and zero scalarized U8/U16 degradation.",
    },
    "dp4a_s8": {
        "require_any": [r"\bIDP\.4A\.S8\b"],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b", r"\bIMAD\.WIDE\b"],
        "note": "Pascal/legacy sm_61 INT8 dp4a path (allows native epilogue I2F since I2FP requires sm_80+).",
    },
    "dp4a_s8_sm70": {
        "require_any": [r"\bIDP\.4A\.S8\b"],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b"],
        "note": "Volta sm_70 INT8 dp4a path (allows Volta 64-bit pointer-stride IMAD.WIDE in prologue/epilogue; audit_tool enforces 0 arithmetic IMAD.WIDE/HI).",
    },
    "imma_s8": {
        "require_any": [
            r"\bIMMA\.(?:16832|8816)\.(?:S8|U8)(?:\.(?:S8|U8))?(?:\.SAT)?\b",
            r"\bIDP\.4A\.(?:S8|U8)\b",
        ],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b", r"\bI2F\b"],
        "note": "Pure INT8 (S8/U8/mixed) Tensor Core or dp4a path with zero FP16 HMMA or I2F fallback.",
    },
    "imma_s8_sm80": {
        "require_any": [
            r"\bIMMA\.16832\.(?:S8|U8)(?:\.(?:S8|U8))?(?:\.SAT)?\b",
        ],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b"],
        "note": "Ampere datacenter sm_80 IMMA.16832.S8 path (sm_80 hardware lowers cvt.rn.f32.s32 to I2F rather than sm_86+ I2FP.F32.S32).",
    },
    "attn_imma_s8": {
        "require_any": [
            r"\bIMMA\.(?:16832|8816)\.(?:S8|U8)(?:\.(?:S8|U8))?(?:\.SAT)?\b",
        ],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b", r"\bI2F(?!\.RP\b)\b"],
        "note": "Attention IMMA.S8 verify path (forbids HMMA and all data-path I2F conversions; allows nvcc I2F.RP emitted for runtime int/int prologue division).",
    },
    "imma_u8": {
        "require_any": [
            r"\bIMMA\.(?:16832|8816)\.(?:U8\.(?:S8|U8)|S8\.U8)(?:\.SAT)?\b",
            r"\bIDP\.4A\.U8\b",
        ],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b", r"\bI2F\b"],
        "note": "Unsigned or mixed-sign INT8 (U8.S8 / S8.U8 / U8.U8, optional .SAT) Tensor Core or dp4a path with zero HMMA/I2F fallback.",
    },
    "imma_s4": {
        "require_any": [
            r"\bIMMA\.(?:16864|8832)\.(?:S4|U4)(?:\.(?:S4|U4))?(?:\.SAT)?\b",
        ],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b"],
        "note": "Native INT4 (IMMA.16864.S4.S4 on sm_80..sm_89 or 8832 on sm_75) with zero HMMA fallback.",
    },
    "bmma_1bit": {
        "require_any": [r"\bBMMA\b"],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b"],
        "note": "1-bit Binary Tensor Core BMMA path with zero FP16 HMMA fallback.",
    },
    "cp_async_zerofill": {
        "require_any": [r"\bLDGSTS\b"],
        "require_all": [],
        "forbid_any": [r"\bBSSY\b"],
        "note": "Predicated hardware cp.async zero-fill (LDGSTS) without divergent BSSY branch guards.",
    },
    "warp_match_atomics": {
        "require_any": [r"\bATOM(?:G|S)?\b", r"(?<!BAR\.)\bRED(?:G|S)?\b"],
        "require_all": [r"\bMATCH\.ANY\b", r"\bPOPC\b"],
        "forbid_any": [],
        "note": "Warp-level peer matching (__match_any_sync + __popc) before single leader global/SMEM atomic.",
    },
    "warp_aggregated_atomics": {
        "require_any": [r"\bATOM(?:G|S)?\b", r"(?<!BAR\.)\bRED(?:G|S)?\b"],
        "require_all": [r"\b(?:VOTE|MATCH\.ANY)\b", r"\bSHFL\b", r"\bPOPC\b"],
        "forbid_any": [],
        "note": "Warp leader-elected aggregated global/SMEM atomics (VOTE/MATCH + SHFL + POPC + single ATOM/RED).",
    },
    "two_level_fp8": {
        "require_any": [r"\bQGMMA\b", r"\bQMMA\b"],
        "require_all": [r"\bFFMA\b"],
        "forbid_any": [],
        "note": "FP8 MMA inner tile with periodic CUDA-core FFMA promotion to FP32 accumulator.",
    },
    "tensor_core": {
        "require_any": [
            r"\bHMMA\b", r"\bIMMA\b", r"\bQMMA\b", r"\bQGMMA\b", r"\bWGMMA\b",
            r"\bHGMMA\b", r"\bIGMMA\b", r"\bBGMMA\b", r"\bOMMA\b", r"\bUMMA\b", r"\bBMMA\b", r"\bDMMA\b",
        ],
        "require_all": [],
        "forbid_any": [],
        "note": "Any Tensor Core MMA instruction emitted in target kernel (Volta..Blackwell).",
    },
    "ldmatrix_stmatrix": {
        "require_any": [r"\bLDSM\.(?:8|16)\.MT?(?:88|816|1616)\b", r"\bSTSM\b", r"\bMOVM\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Warp-level ldmatrix (normal or .trans MT88) / stmatrix / movmatrix SMEM-to-register tile transfers.",
    },
    "async_copy": {
        "require_any": [r"\bLDGSTS\b", r"\bUTMALDG\b", r"\bUTMASTG\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Hardware asynchronous global-to-shared transfer (cp.async LDGSTS or TMA).",
    },
    "mufu_ex2": {
        "require_any": [r"\bMUFU\.EX2\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Fast SFU base-2 exponential (ex2.approx.f32) instead of full libdevice exp().",
    },
    "lop3_dequant": {
        "require_any": [r"\bLOP3\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Three-input LOP3 bit manipulation for in-register quantized weight unpacking.",
    },
    "ldg_streaming": {
        "require_any": [r"\bLDG\.E\.(?:CG|CS|CI)\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Explicit global load cache modifier hint (CG/CS/CI).",
    },
    "zero_spills": {
        "require_any": [],
        "require_all": [],
        "forbid_any": [r"\bSTL(?:\.\w+)?\b", r"\bLDL(?:\.\w+)?\b"],
        "note": "Zero local-memory register spills (no STL/LDL instructions).",
    },
    "no_imad_wide_hi": {
        "require_any": [],
        "require_all": [],
        "forbid_any": [r"\bIMAD\.WIDE\b", r"\bIMAD\.HI\b"],
        "note": "Zero 4-cycle 64-bit/high-half integer multiplies in scalar loop.",
    },
    "pdl_overlap": {
        "require_any": [r"\bGRIDDEPCONTROL\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Programmatic Dependent Launch (griddepcontrol) prologue overlap.",
    },
    "clc_scheduler": {
        "require_any": [r"\bCLC\.TRY_CANCEL\b", r"\bCLC\.QUERY\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Cluster Launch Control dynamic work-stealing instructions (sm_100+).",
    },
    "redux_warp_max": {
        "require_any": [r"\bC?REDUX\.(?:SYNC\.)?MAX\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Single-instruction sm_80+/sm_100+ hardware warp max (REDUX.MAX / CREDUX.MAX) replacing 5x SHFL.BFLY.",
    },
    "f2ip_pack_s8": {
        "require_any": [r"\bF2IP\.S8\b"],
        "require_all": [],
        "forbid_any": [r"\bPRMT\b"],
        "note": "sm_80+ cvt.pack.sat.s8.s32.b32 lowers 4x float->int8 clamp+pack into 2x F2IP.S8.F32.NTZ with zero PRMT.",
    },
    "no_kloop_ffma": {
        "require_any": [r"\bIMMA\b", r"\bIDP\.4A\b"],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b", r"\bFFMA\b"],
        "note": "Pure-INT IMMA/dp4a GEMM (e.g. per-channel int16 IMAD scale fold or kScaleK=0) with zero FFMA/HMMA.",
    },
    "atom_red_zero": {
        "require_any": [],
        "require_all": [],
        "forbid_any": [r"\bATOM(?:G|S)?(?:\.\w+)?\b", r"(?<!BAR\.)(?<!BAR\.CTA\.)\bRED(?:G|S)?(?:\.\w+)?\b"],
        "note": "Deterministic ATOM==0, RED==0 invariant (excludes BAR.RED.POPC barrier reductions; forbids global/SMEM atomics).",
    },
    "magic_rcp_nr": {
        "require_any": [r"\bIADD3\b[^\n]*0x7[eE][fF]311[cC]2"],
        "require_all": [r"\bFFMA\b"],
        "forbid_any": [r"\bF2I\b"],
        "note": "Magic-constant 1/x (0x7EF311C2 - bits) + FFMA Newton-Raphson offloads MUFU.RCP without VQ_MUFU F2I stalls.",
    },
    "magic_rsq_nr": {
        "require_any": [r"\bIADD3\b[^\n]*0x5[fF]375(?:[aA]86|9[dD][fF])"],
        "require_all": [r"\bFFMA\b"],
        "forbid_any": [r"\bF2I\b"],
        "note": "Magic-constant 1/sqrt(x) (0x5F375A86 - (bits>>1)) + FFMA NR offloads MUFU.RSQ on ILP>=4 epilogues.",
    },
    "tanh_approx_f32": {
        "require_any": [r"\bMUFU\.TANH\b"],
        "require_all": [],
        "forbid_any": [r"\bMUFU\.EX2\b"],
        "note": "Single-MUFU tanh.approx.f32 lowering for SiLU/sigmoid (+86.8% vs EX2+RCP on sm_89).",
    },
    "fma_magic_mod": {
        "require_any": [r"\bF(?:ADD|FMA)\b[^\n]*(?:0x4[bB]400000|1\.2582912e\+07|12582912)"],
        "require_all": [r"\bFFMA\b"],
        "forbid_any": [r"\bIMAD\.HI\b"],
        "note": "Ozaki-II centered modulo via FFMA magic-bias 12582912.0f (+68.9% vs native % m, zero 4-cyc IMAD.HI).",
    },
    "no_scalar_f2i_i2f": {
        "require_any": [],
        "require_all": [],
        "forbid_any": [r"\bF2I\b", r"\bI2F\b", r"\bF2F\b"],
        "note": "Zero scalar mio_pipe F2I/I2F/F2F conversions (use int_pipe F2IP/I2FP/F2FP or magic-bias FADD to avoid VQ_MUFU contention).",
    },
    "pdl_wait": {
        "require_any": [],
        "require_all": [r"\bACQBULK\b"],
        "forbid_any": [r"\bLDG\.E(?:\.[A-Z0-9_]+)*\.CONSTANT\b"],
        "note": "Hopper+ sm_90 PDL `griddepcontrol.wait` MUST emit `ACQBULK` and avoid `LDG.E.CONSTANT` hoisting/elision caused by `const __restrict__` on dependent inputs before wait.",
    },
    "no_divergent_ldc": {
        "require_any": [],
        "require_all": [],
        "forbid_any": [r"\bLDC(?:\.[A-Z0-9]+)*\b[^\n]*c\[[^\]]+\]\[\s*(?:[^\]]*\+\s*)?R\d+\b"],
        "note": "Zero divergent constant-cache `LDC c[bank][R*]` lookups (11.0x slower than 4-word `table16` PRMT register LUT on sm_89).",
    },
    "hmma_884": {
        "require_any": [r"\bHMMA\.884\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Volta sm_70 HMMA.884 Tensor Core instructions (M>=16 FP16-staged path).",
    },
    "imma_8816_s8": {
        "require_any": [r"\bIMMA\.8816\.S8\.S8\b"],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b"],
        "note": "Turing sm_75 native INT8 Tensor Core IMMA.8816.S8.S8 with zero HMMA fallback.",
    },
    "imma_8832_s4": {
        "require_any": [r"\bIMMA\.8832\.S4\.S4\b"],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b"],
        "note": "Turing sm_75 native INT4 Tensor Core IMMA.8832.S4.S4 with zero HMMA fallback.",
    },
    "bmma_88128_xor": {
        "require_any": [r"\bBMMA\.88128\.XOR\.POPC\b"],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b"],
        "note": "Turing sm_75 1-bit Binary Tensor Core BMMA.88128.XOR.POPC.",
    },
    "bmma_168256_and": {
        "require_any": [r"\bBMMA\.168256\.AND\.POPC\b"],
        "require_all": [],
        "forbid_any": [r"\bHMMA\b"],
        "note": "Ampere/Ada/Hopper 1-bit Binary Tensor Core BMMA.168256.AND.POPC (sm_80..sm_90a).",
    },
    "wgmma_mma": {
        "require_any": [r"\b(?:QGMMA|IGMMA|HGMMA|WGMMA)\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Hopper sm_90a warpgroup-level async Tensor Core MMA (QGMMA/IGMMA/HGMMA).",
    },
    "tcgen05_utcmma": {
        "require_any": [r"\bUTC(?:IMMA|OMMA|HMMA)\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Blackwell DC sm_100a/sm_103a 5th-gen tcgen05 TMEM Tensor Core instructions.",
    },
    "credux_f32": {
        "require_any": [r"\bCREDUX\.(?:MAX|MIN)\.F32\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Blackwell DC sm_100a-only hardware FP32 warp reduction (rejected on sm_120a).",
    },
    "omma_sf": {
        "require_any": [r"\bOMMA\.SF\.16864\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Consumer Blackwell sm_120a/sm_121a block-scaled FP4 Tensor Core OMMA.SF.16864.",
    },
    "ldsm_mt1616": {
        "require_any": [r"\bLDSM\.8\.MT1616\b"],
        "require_all": [],
        "forbid_any": [],
        "note": "Blackwell sm_120a+ 8-bit 16x16 transposed matrix load from SMEM (LDSM.8.MT1616).",
    },
    "pdl_gdc": {
        "require_any": [],
        "require_all": [r"\bACQBULK\b", r"\bPREEXIT\b"],
        "forbid_any": [],
        "note": "Hopper+ sm_90+ Programmatic Dependent Launch (griddepcontrol.wait + launch_dependents).",
    },
}

_FUNC_HDR_RE = re.compile(r"^\s*Function\s*:\s*(\S+)", re.MULTILINE)
_ARCH_HDR_RE = re.compile(r"^\s*code\s+for\s+(sm_\w+)", re.MULTILINE | re.IGNORECASE)
_SASS_ADDR_INSN_RE = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s+(.*)$")


def _demangle_names(names: list[str]) -> dict[str, str]:
    dmap = _demangle_symbols(names)
    return {n: dmap.get(n, n) for n in names}


def _parse_sass_functions_with_addrs(sass_text: str) -> list[dict[str, Any]]:
    """Split `cuobjdump --dump-sass` output into per-(arch, function) instruction blocks."""
    matches = list(_FUNC_HDR_RE.finditer(sass_text))
    if not matches:
        return []
    arch_marks = [(m.start(), m.group(1).lower()) for m in _ARCH_HDR_RE.finditer(sass_text)]
    raw_names = [m.group(1) for m in matches]
    demangled = _demangle_names(raw_names)
    funcs: list[dict[str, Any]] = []
    for idx, m in enumerate(matches):
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(sass_text)
        block = sass_text[start:end]
        arch = ""
        for pos, a_name in arch_marks:
            if pos < m.start():
                arch = a_name
            else:
                break
        insns: list[tuple[str, str]] = []
        for ln in block.splitlines():
            mi = _SASS_ADDR_INSN_RE.match(ln)
            if mi:
                insns.append((mi.group(1), mi.group(2).strip()))
        raw_name = m.group(1)
        funcs.append({
            "arch": arch,
            "mangled": raw_name,
            "demangled": demangled.get(raw_name, raw_name),
            "insns": insns,
            "insn_count": len(insns),
            "insn_text": "\n".join(txt for _, txt in insns),
        })
    return funcs


def _parse_sass_functions(sass_text: str) -> list[dict[str, Any]]:
    return _parse_sass_functions_with_addrs(sass_text)


def _load_signatures(custom_path: Path | None) -> dict[str, dict[str, Any]]:
    merged = {k: dict(v) for k, v in SASS_METHOD_SIGNATURES.items()}
    if custom_path is not None:
        raw = json.loads(custom_path.read_text(encoding="utf-8"))
        entries = raw.get("methods", raw) if isinstance(raw, dict) else {}
        if not isinstance(entries, dict):
            raise RuntimeError(f"Custom signatures JSON at {custom_path} must be an object.")
        for mid, spec in entries.items():
            if not isinstance(spec, dict):
                continue
            # Support both native schema and legacy `sass_patterns` + `require_any` bool schema
            if "sass_patterns" in spec and "require_any" in spec and isinstance(spec["require_any"], bool):
                pats = list(spec.get("sass_patterns") or [])
                merged[mid] = {
                    "require_any": pats if spec["require_any"] else [],
                    "require_all": [] if spec["require_any"] else pats,
                    "forbid_any": list(spec.get("forbid_any") or []),
                    "note": str(spec.get("note") or ""),
                }
            else:
                merged[mid] = {
                    "require_any": list(spec.get("require_any") or []),
                    "require_all": list(spec.get("require_all") or []),
                    "forbid_any": list(spec.get("forbid_any") or []),
                    "note": str(spec.get("note") or ""),
                }
    return merged


def _match_counts(patterns: list[str], insn_text: str) -> dict[str, int]:
    return {p: len(re.findall(p, insn_text, re.IGNORECASE)) for p in patterns}


def verify_sass_binary(
    binary_path: Path,
    methods: list[str],
    *,
    kernel_regex: str | None = None,
    signatures_path: Path | None = None,
    sass_text_override: str | None = None,
) -> dict[str, Any]:
    """Verify compiled binary SASS against required and forbidden instruction patterns."""
    if not methods:
        raise RuntimeError("Provide at least one `--expect <method>` for `sass-verify`.")
    sigs = _load_signatures(signatures_path)
    unknown = [m for m in methods if m not in sigs]
    if unknown:
        raise RuntimeError(
            f"Unknown sass-verify method(s): {', '.join(unknown)}. "
            f"Run `gpu_diag.py sass-verify --list-methods` to inspect available methods."
        )

    if sass_text_override is not None:
        sass_text = sass_text_override
    else:
        if not binary_path.is_file():
            raise RuntimeError(f"Binary/cubin/fatbin not found: {binary_path}")
        res = run_cuobjdump(binary_path, ["--dump-sass"], timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"cuobjdump --dump-sass failed: {(res.stderr or res.stdout).strip()[:400]}")
        sass_text = res.stdout or ""

    all_funcs = _parse_sass_functions(sass_text)
    if not all_funcs:
        raise RuntimeError(
            f"No SASS functions found in `{binary_path}` (ensure it contains CUDA cubin code, not PTX-only)."
        )

    if kernel_regex:
        kpat = re.compile(kernel_regex, re.IGNORECASE)
        funcs = [f for f in all_funcs if kpat.search(f["mangled"]) or kpat.search(f["demangled"])]
        if not funcs:
            avail = [f["demangled"] for f in all_funcs[:12]]
            raise RuntimeError(
                f"Kernel regex `{kernel_regex}` matched 0 SASS functions in `{binary_path}`. "
                f"Available: {avail}"
            )
    else:
        funcs = all_funcs

    # Group matched functions by SM arch slice so a multi-SM fatbin cannot hide a degraded arch slice behind another SM.
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for f in funcs:
        by_arch.setdefault(str(f.get("arch") or "default"), []).append(f)
    combined_insns = "\n".join(f["insn_text"] for f in funcs)
    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    for mid in methods:
        spec = sigs[mid]
        req_any = list(spec.get("require_any") or [])
        req_all = list(spec.get("require_all") or [])
        forb_any = list(spec.get("forbid_any") or [])

        any_hits = _match_counts(req_any, combined_insns)
        all_hits = _match_counts(req_all, combined_insns)
        forb_hits = _match_counts(forb_any, combined_insns)

        reasons: list[str] = []
        for arch_key, arch_funcs in by_arch.items():
            arch_insns = "\n".join(f["insn_text"] for f in arch_funcs)
            a_any = _match_counts(req_any, arch_insns)
            a_all = _match_counts(req_all, arch_insns)
            a_forb = _match_counts(forb_any, arch_insns)
            tag = f"[{arch_key}] " if len(by_arch) > 1 else ""
            if req_any and not any(c > 0 for c in a_any.values()):
                reasons.append(f"{tag}missing any of required patterns {req_any}")
            if not all(c > 0 for c in a_all.values()):
                missing_all = [p for p, c in a_all.items() if c == 0]
                reasons.append(f"{tag}missing required patterns {missing_all}")
            forb_found = {p: c for p, c in a_forb.items() if c > 0}
            if forb_found:
                reasons.append(f"{tag}matched forbidden degradation pattern(s) {forb_found}")

        passed = len(reasons) == 0

        if not passed:
            failures.append(f"{mid}: {'; '.join(reasons)}")

        checks.append({
            "method": mid,
            "passed": passed,
            "require_any_hits": any_hits,
            "require_all_hits": all_hits,
            "forbid_any_hits": forb_hits,
            "reasons": reasons,
            "note": spec.get("note", ""),
        })

    return {
        "kind": "sass_verify",
        "binary": str(binary_path),
        "kernel_regex": kernel_regex,
        "matched_functions": [f["demangled"] for f in funcs],
        "matched_function_count": len(funcs),
        "total_insns_scanned": sum(f["insn_count"] for f in funcs),
        "passed": len(failures) == 0,
        "failure_count": len(failures),
        "failures": failures,
        "checks": checks,
    }


def list_sass_methods(signatures_path: Path | None = None) -> list[dict[str, Any]]:
    sigs = _load_signatures(signatures_path)
    return [
        {
            "method": k,
            "require_any": v.get("require_any", []),
            "require_all": v.get("require_all", []),
            "forbid_any": v.get("forbid_any", []),
            "note": v.get("note", ""),
        }
        for k, v in sorted(sigs.items())
    ]


_RES_FUNC_RE = re.compile(r"^\s*Function\s+(\S+)\s*:\s*$")
_RES_KV_RE = re.compile(r"\b(REG|STACK|SHARED|LOCAL|BAR|BARRIERS):(\d+)\b")
_RES_CMEM_RE = re.compile(r"\bCONSTANT\[\d+\]:(\d+)\b")

_OPCODE_BUCKETS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("IMMA", re.compile(r"\bIMMA\b")),
    ("BMMA", re.compile(r"\bBMMA\b")),
    ("HMMA", re.compile(r"\bHMMA\b")),
    ("QMMA", re.compile(r"\b(?:Q(?:G)?MMA|WGMMA|HGMMA|IGMMA|BGMMA|OMMA|UMMA|DMMA)\b")),
    ("IDP", re.compile(r"\bIDP\.4A\b")),
    ("FFMA", re.compile(r"\bFFMA\b")),
    ("FADD_FMUL", re.compile(r"\bF(?:ADD|MUL|SETP?|MNMX)\b")),
    ("IMAD_WIDE_HI", re.compile(r"\bIMAD\.(?:WIDE|HI)\b")),
    ("IADD3_IMAD", re.compile(r"\b(?:IADD3|IMAD(?:\.(?!WIDE|HI)|\b))")),
    ("BIT_PACK", re.compile(r"\b(?:LOP3|PRMT|SHF|SGXT|LEA)\b")),
    ("MUFU", re.compile(r"\bMUFU\b")),
    ("CVT_FP_INT", re.compile(r"\b(?:F2I|I2F|F2IP|I2FP|F2F|F2FP)\b")),
    ("LDG", re.compile(r"\bLDG(?:\.|\b)")),
    ("STG", re.compile(r"\bSTG(?:\.|\b)")),
    ("LDS", re.compile(r"\bLDS(?:\.|\b)")),
    ("STS", re.compile(r"\bSTS(?:\.|\b)")),
    ("LDSM", re.compile(r"\b(?:LDSM|STSM|MOVM)\b")),
    ("LDGSTS", re.compile(r"\b(?:LDGSTS|UTMALDG|UTMASTG)\b")),
    ("STL", re.compile(r"\bSTL(?:\.|\b)")),
    ("LDL", re.compile(r"\bLDL(?:\.|\b)")),
    ("SHFL", re.compile(r"\bSHFL\b")),
    ("WARP_COLL", re.compile(r"\b(?:C?REDUX|VOTE|MATCH)\b")),
    ("BAR", re.compile(r"\bBAR(?:\.|\b)")),
    ("WARPSYNC_BSSY", re.compile(r"\b(?:WARPSYNC|BSSY|BSYNC)\b")),
    ("ATOM_RED", re.compile(r"(?<!BAR\.)(?<!BAR\.CTA\.)\b(?:ATOM|RED)(?:G|S)?(?:\.|\b)")),
    ("CALL_RET", re.compile(r"\b(?:CALL|RET)\b")),
    ("CCTL_MEMBAR", re.compile(r"\b(?:CCTL|MEMBAR)\b")),
)


_RES_ARCH_RE = re.compile(r"(?:^|\b)(?:arch\s*=\s*|code\s+for\s+)(sm_\w+)", re.IGNORECASE)


def _parse_resource_usage(res_text: str) -> dict[tuple[str, str], dict[str, int]]:
    """Parse `cuobjdump --dump-resource-usage` into `{(arch, mangled_name): {regs, stack_bytes, smem_bytes, local_bytes, cmem_bytes, barriers}}`."""
    out: dict[tuple[str, str], dict[str, int]] = {}
    cur_arch = ""
    cur: tuple[str, str] | None = None
    for ln in res_text.splitlines():
        ma = _RES_ARCH_RE.search(ln)
        if ma:
            cur_arch = ma.group(1).lower()
            cur = None
            continue
        mf = _RES_FUNC_RE.match(ln)
        if mf:
            cur = (cur_arch, mf.group(1))
            out[cur] = {"regs": 0, "stack_bytes": 0, "smem_bytes": 0, "local_bytes": 0, "cmem_bytes": 0, "barriers": 0}
            continue
        if cur is None:
            continue
        if ln.strip().startswith("Common:") or ln.strip().startswith("Resource usage:"):
            cur = None
            continue
        rec = out[cur]
        for k, v in _RES_KV_RE.findall(ln):
            iv = int(v)
            if k == "REG":
                rec["regs"] = iv
            elif k == "STACK":
                rec["stack_bytes"] = iv
            elif k == "SHARED":
                rec["smem_bytes"] = iv
            elif k == "LOCAL":
                rec["local_bytes"] = iv
            elif k in ("BAR", "BARRIERS"):
                rec["barriers"] = iv
        cm = sum(int(v) for v in _RES_CMEM_RE.findall(ln))
        if cm:
            rec["cmem_bytes"] += cm
    return out


def inspect_sass_binary(
    binary_path: Path,
    *,
    kernel_regex: str | None = None,
    grep_regex: str | None = None,
    context_lines: int = 2,
    resources_only: bool = False,
    sass_text_override: str | None = None,
    resource_text_override: str | None = None,
) -> dict[str, Any]:
    """Inspect per-kernel SASS resources, opcode histograms, and optional filtered SASS snippets."""
    if resource_text_override is not None:
        res_text = resource_text_override
    else:
        if not binary_path.is_file():
            raise RuntimeError(f"Binary/cubin/fatbin not found: {binary_path}")
        r_res = run_cuobjdump(binary_path, ["--dump-resource-usage"], timeout=120)
        res_text = r_res.stdout or "" if r_res.returncode == 0 else ""

    res_map = _parse_resource_usage(res_text)

    if resources_only and sass_text_override is None and not grep_regex:
        all_keys = list(res_map.keys())
        dem_map = _demangle_names([nm for _, nm in all_keys])
        kpat = re.compile(kernel_regex, re.IGNORECASE) if kernel_regex else None
        funcs_out: list[dict[str, Any]] = []
        for arch_k, raw_name in all_keys:
            dem = dem_map.get(raw_name, raw_name)
            if kpat and not (kpat.search(raw_name) or kpat.search(dem)):
                continue
            rc = res_map[(arch_k, raw_name)]
            funcs_out.append({
                "arch": arch_k,
                "mangled": raw_name,
                "demangled": dem,
                "insn_count": None,
                **rc,
                "opcodes": {},
                "grep_matches": [],
            })
        if kernel_regex and not funcs_out:
            raise RuntimeError(
                f"Kernel regex `{kernel_regex}` matched 0 functions in `{binary_path}`."
            )
        return {
            "kind": "sass_inspect",
            "binary": str(binary_path),
            "kernel_regex": kernel_regex,
            "grep_regex": grep_regex,
            "resources_only": True,
            "matched_function_count": len(funcs_out),
            "functions": funcs_out,
        }

    if sass_text_override is not None:
        sass_text = sass_text_override
    else:
        if not binary_path.is_file():
            raise RuntimeError(f"Binary/cubin/fatbin not found: {binary_path}")
        r_sass = run_cuobjdump(binary_path, ["--dump-sass"], timeout=120)
        if r_sass.returncode != 0:
            raise RuntimeError(f"cuobjdump --dump-sass failed: {(r_sass.stderr or r_sass.stdout).strip()[:400]}")
        sass_text = r_sass.stdout or ""

    all_funcs = _parse_sass_functions_with_addrs(sass_text)
    if not all_funcs:
        raise RuntimeError(
            f"No SASS functions found in `{binary_path}` (ensure it contains CUDA cubin code, not PTX-only)."
        )

    if kernel_regex:
        kpat = re.compile(kernel_regex, re.IGNORECASE)
        funcs = [f for f in all_funcs if kpat.search(f["mangled"]) or kpat.search(f["demangled"])]
        if not funcs:
            avail = [f["demangled"] for f in all_funcs[:12]]
            raise RuntimeError(
                f"Kernel regex `{kernel_regex}` matched 0 SASS functions in `{binary_path}`. "
                f"Available: {avail}"
            )
    else:
        funcs = all_funcs

    gpat = re.compile(grep_regex, re.IGNORECASE) if grep_regex else None
    ctx_n = max(0, int(context_lines))
    funcs_out = []
    for f in funcs:
        insns: list[tuple[str, str]] = f["insns"]
        insn_text = "\n".join(txt for _, txt in insns)
        opcodes = {name: len(pat.findall(insn_text)) for name, pat in _OPCODE_BUCKETS}
        grep_matches: list[dict[str, Any]] = []
        if gpat is not None:
            hit_idxs = {i for i, (_, txt) in enumerate(insns) if gpat.search(txt)}
            include_idxs: set[int] = set()
            for hi in hit_idxs:
                for j in range(max(0, hi - ctx_n), min(len(insns), hi + ctx_n + 1)):
                    include_idxs.add(j)
            for j in sorted(include_idxs):
                addr, txt = insns[j]
                grep_matches.append({
                    "index": j,
                    "address": f"0x{addr}",
                    "is_match": j in hit_idxs,
                    "line": txt,
                })
        f_arch = str(f.get("arch") or "").lower()
        rc = (
            res_map.get((f_arch, f["mangled"]))
            or res_map.get(("", f["mangled"]))
            or {"regs": None, "stack_bytes": None, "smem_bytes": None, "local_bytes": None, "cmem_bytes": None, "barriers": None}
        )
        funcs_out.append({
            "arch": f_arch,
            "mangled": f["mangled"],
            "demangled": f["demangled"],
            "insn_count": len(insns),
            **rc,
            "opcodes": opcodes,
            "grep_matches": grep_matches,
        })

    return {
        "kind": "sass_inspect",
        "binary": str(binary_path),
        "kernel_regex": kernel_regex,
        "grep_regex": grep_regex,
        "resources_only": False,
        "matched_function_count": len(funcs_out),
        "functions": funcs_out,
    }

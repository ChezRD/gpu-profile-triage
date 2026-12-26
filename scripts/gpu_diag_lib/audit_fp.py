"""Pure-INT FP materialization, SMEM FP tile, and bitcast-smuggling source scanners."""
from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# Subcommand 3: Binary (cuobjdump STACK/LOCAL/REG) + Source Buffer/Dead-Code Audit
# ---------------------------------------------------------------------------

_FP_MAT_REMEDIATION: dict[str, tuple[str, str]] = {
    "FP_MAT_RESIDUAL": (
        "Residual stream materialized as FP16/FP32 global tensor",
        "Replace with Pure-INT32 Block-Exponent residual (`int32_t d_h[M,H]` + `int8_t d_h_shift[M]` per-token power-of-2 exponent `s`; exact IEEE-754 scale via bit-cast `((127 + s) << 23u)`, 100% associative `IADD`, 22-26b dynamic range, 0 FP residual DRAM).",
    ),
    "FP_MAT_LOGITS_HEAD": (
        "Vocab logits/probabilities materialized as FP16/FP32 global tensor",
        "Compute `argmax` / top-k / LSE directly in registers from `int32` dot accumulators + warp XOR butterfly (`xor 1,2,4,8,16`) and write ONLY `int32_t token_id` (0 `[M,Vocab]` float* buffer; optional certified Q8 screen + exact survivor recheck).",
    ),
    "FP_MAT_KV_OR_STATE": (
        "KV cache or recurrent GDN/SSM state materialized as FP16/FP32",
        "Use 1-copy `INT32` fixed-point or FP32 `Ozaki-2`/`Ozaki-3`/`CRT` (`int8` mantissa slices + shared exponent `(__float_as_uint(x)>>23)&0xFF` -> `3x`/`6x IMMA.S8`) for GDN/SSM state, and packed `uint32_t` `K5V5` (`hi4`+`lo1` bitplane) / `Q8_0` / `K4V4` + `BMMA.168256.XOR.POPC` 1-bit sign pre-filter for KV.",
    ),
    "FP_MAT_GEMM_EPILOGUE": (
        "GEMM/FFN/QKV intermediate output materialized as FP16/FP32",
        "Fuse epilogue directly from `int32` Tensor-Core accumulators in XOR-swizzled SMEM (or FP32 Ozaki-2/3/CRT `int8` slices on `IMMA.16832.S8` when full FP32 precision is required): `SiLU(g)*u` via 3-op `tanh.approx` (`0.5f*x*(1+tanh(0.5f*x))`) or 256-entry `__shared__ int16_t` LUT -> scale & clamp `[-127,127]` -> pack 4x `int8` into `uint32_t` (`__byte_perm`/`prmt.b32`) + power-of-2/E8M0 scale.",
    ),
    "FP_MAT_NORM_ACTIVATION": (
        "Norm/FWHT/RoPE activation materialized as FP16/FP32 global buffer",
        "Fuse `RMSNorm + FWHT + INT8/INT4 quant` in 1 SMEM/register pass: FWHT = pure integer butterfly `a'=a+b, b'=a-b` (fold `1/sqrt(N)` into shift/scale constant); compute `inv_rms` in registers (`0x5f3759df - (bits>>1)` + 1 NR step or `__frsqrt_rn`), immediately quantize `int32 -> int8` before store.",
    ),
    "FP_MAT_INTERMEDIATE_GENERIC": (
        "Mutable FP16/FP32 intermediate device buffer in pure-INT pipeline",
        "Keep tensors packed INT (`int8`/`int4`/`int32` + shift/E8M0 scale) in DRAM, unpack in registers via `lop3.b32`/`prmt.b32`/`__byte_perm`/Magic-Float (`0x4B000000` bias add-sub), compute on `IMMA`/`dp4a`/`BMMA`, and fuse consumer in SMEM. Use Schraudolph bit-cast `(int32_t)(x*12102203.0f)+1064866805` for fast `exp2` or `((127+k)<<23u)` for exact `2^k`.",
    ),
    "FP_MAT_SMEM_HALF_OR_FP64": (
        "FP16/BF16/FP64 shared-memory buffer materialized in pure-INT kernel",
        "Never allocate `__shared__ half`/`__nv_bfloat16`/`double` tiles: store packed `int8_t`/`int16_t`/`uint32_t` + `ue8m7_t`/shift block-exponent in XOR-swizzled SMEM (2x-4x less SMEM -> higher CTA/SM occupancy, zero F2F/HFMA2 conversion).",
    ),
    "FP_MAT_SMEM_FLOAT_TILE": (
        "Large or 2D FP32 shared-memory tile materialized in pure-INT kernel",
        "Eliminate 2D/large `__shared__ float` tiles (burns 2x-4x SMEM & caps CTA/SM occupancy): buffer inputs as packed `__shared__ uint32_t`/`int8_t`/`int16_t` + `ue8m7_t`/shift scale (access via `LDS.32`/`LDS.128`, NEVER scalar `LDS.S8`!), or pack IMMA/Ozaki-2 slices directly as `int8_t` with XOR swizzle (`0` bank conflicts). Only retain a static FP32 SMEM tile if mathematically unavoidable AND annotate the declaration (inline or preceding line) with `// OZAKI_FP32_BOUNDARY(reason=tri_solve|ozaki_accum|wy_recurrence, proof=<numeric math/SMEM proof >=20 chars>)`.",
    ),
    "FP_BITCAST_STORAGE_SMUGGLING": (
        "IEEE-754 float bits smuggled into `int32_t*`/`uint32_t*` global buffer or `__shared__ int32_t[]` array",
        "NEVER smuggle float bits into `int32_t*` / `__shared__ int32_t[]` via `__float_as_int` (`0`-diff identical SASS, `4 B/elem`, `0 B` saved, and `64.5x` slower if `atomicCAS` replaces `atomicAdd(float*)`). Either truly compress to `1 B` `int8_t`/`int4` (`4.4-6.5x` DRAM, `5.3x` SMEM occupancy) OR declare honest `float*` / `__shared__ float` with `// FP32_BOUNDARY(reason=residual_fp32|split_partial|atomic_accum|training_state|host_boundary, proof=<numeric >=20 chars>)` / `// OZAKI_FP32_BOUNDARY(...)` (small 1D partials `d_part_ml`/`d_lse`/`d_loss`/`d_atomic_*` and `__shared__ float[<=256]` are already allowed directly).",
    ),
}

_SMEM_FP_DECL_RE = re.compile(
    r"(?P<prefix>(?:\b(?:extern|static|volatile)\s+|alignas\s*\([^)]*\)\s*)*)"
    r"\b__shared__\b\s*"
    r"(?:(?:alignas\s*\([^)]*\)|volatile)\s+)*"
    r"\b(?P<dtype>__half2?|half2?|__nv_bfloat162?|double2?|float[24]?)\b\s+"
    r"(?P<decls>[^;]+);"
)
_SMEM_HALF_CAST_RE = re.compile(
    r"reinterpret_cast\s*<\s*(?!const\b)(__half2?|half2?|__nv_bfloat162?|double2?)\s*\*\s*>\s*\(\s*&?\s*(sm[A-Za-z0-9_]*|sx\b|sh[A-Za-z0-9_]*)"
)


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([<":
            depth += 1
        elif ch in ")]>" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _extract_bracket_dims(decl: str) -> tuple[str, list[str]]:
    m = re.match(r"^\*?\s*([A-Za-z_][A-Za-z0-9_]*)", decl.strip())
    if not m:
        return "", []
    name = m.group(1)
    rest = decl.strip()[m.end():]
    dims: list[str] = []
    i = 0
    while i < len(rest):
        if rest[i] == "[":
            depth = 1
            j = i + 1
            while j < len(rest) and depth > 0:
                if rest[j] == "[":
                    depth += 1
                elif rest[j] == "]":
                    depth -= 1
                j += 1
            dims.append(rest[i + 1 : j - 1].strip())
            i = j
        else:
            i += 1
    return name, dims


def _estimate_dim_max_int(expr: str) -> int | None:
    s = expr.strip()
    if not s:
        return None
    if re.fullmatch(r"\d+", s):
        return int(s)
    # Handle ternary `cond ? A : B` or simple `A + B` with integer literals
    m_tern = re.fullmatch(r"[^?]+\?\s*(\d+)\s*:\s*(\d+)", s)
    if m_tern:
        return max(int(m_tern.group(1)), int(m_tern.group(2)))
    m_add = re.fullmatch(r"(\d+)\s*\+\s*(\d+)", s)
    if m_add:
        return int(m_add.group(1)) + int(m_add.group(2))
    return None


_SMEM_WARP_REDUCE_NAME_RE = re.compile(
    r"^(?:sm|s)_(?:red|reduce|warp|bv|best|amax|max|min|sum|ss|am)(?:$|_|\d)",
    re.I,
)
_OZAKI_ALLOWED_REASONS = frozenset({"tri_solve", "ozaki_accum", "wy_recurrence"})
_OZAKI_BOUNDARY_TAG_RE = re.compile(r"//[^\n]*\bOZAKI_FP32_BOUNDARY\b")
_FP32_BOUNDARY_ALLOWED_REASONS = frozenset({"residual_fp32", "split_partial", "atomic_accum", "training_state", "host_boundary"})
_FP32_BOUNDARY_TAG_RE = re.compile(r"//[^\n]*\b(?<!OZAKI_)FP32_BOUNDARY\b")
_OZAKI_PLACEHOLDER_PROOF_RE = re.compile(
    r"\b(?:todo|tbd|fixme|placeholder|wip)\b",
    re.I,
)
_BITCAST_PARAM_NAME_RE = re.compile(
    r"\b(?:const\s+)?(?:int32_t|uint32_t|int|unsigned)\s*\*\s*(?:__restrict__\s*)?"
    r"([A-Za-z_][A-Za-z0-9_]*(?:f32_?bits|fp32_?bits|float_?bits|out_bits|in_bits)[A-Za-z0-9_]*)",
    re.I,
)
_BITCAST_STORE_LHS_RE = re.compile(
    r"(?P<lhs>(?:\*\s*reinterpret_cast\s*<[^>]+>\s*\([^)]+\)|[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])+))\s*=\s*(?P<rhs>[^;]+)"
)
_FLOAT_AS_INT_CALL_RE = re.compile(r"\b__float_as_(?:int|uint)\s*\(")


_BITCAST_TOP_RHS_RE = re.compile(
    r"^(?:(?:static_cast\s*<[^>]+>\s*\()?(?:make_(?:int|uint)[24]\s*\([^;]*?)?|"
    r"[^?;(]*\?\s*(?:static_cast\s*<[^>]+>\s*\()?)__float_as_(?:int|uint)\s*\("
)


def _scan_bitcast_smuggling_line(ln: str) -> list[dict[str, str]]:
    """Detect smuggling IEEE-754 float bits into `int32_t*` / `__shared__ int32_t[]` while allowing register bit-tricks & function args."""
    code = ln.split("//", 1)[0]
    hits: list[dict[str, str]] = []
    for mp in _BITCAST_PARAM_NAME_RE.finditer(code):
        hits.append({"buffer": mp.group(1), "dtype": "int32_t(f32bits)"})
    for ms in _BITCAST_STORE_LHS_RE.finditer(code):
        rhs = ms.group("rhs").strip()
        if not _BITCAST_TOP_RHS_RE.search(rhs):
            continue
        is_raw_smuggle = False
        for mc in _FLOAT_AS_INT_CALL_RE.finditer(rhs):
            # Ignore calls nested inside a normal function (e.g. `foo(__float_as_int(x), y)`)
            pre = rhs[: mc.start()].rstrip()
            if pre and re.search(r"[A-Za-z0-9_]\s*\([^()]*$", pre) and not re.search(r"\b(?:make_(?:int|uint)[24]|static_cast\s*<[^>]+>)\s*\([^()]*$", pre):
                continue
            depth = 0
            end_p = -1
            for j in range(mc.end() - 1, len(rhs)):
                if rhs[j] == "(":
                    depth += 1
                elif rhs[j] == ")":
                    depth -= 1
                    if depth == 0:
                        end_p = j + 1
                        break
            tail = rhs[end_p:].lstrip() if end_p != -1 else ""
            if re.match(r"^(?:>>|<<|&|\^|\|\s*0x|-\s*0x4[bB])", tail):
                continue
            if pre.endswith("(") and re.match(r"^\)\s*(?:>>|<<|&)", tail):
                continue
            is_raw_smuggle = True
            break
        if is_raw_smuggle:
            lhs = ms.group("lhs").strip()
            bname = re.sub(r"\s+", "", lhs)[:48]
            hits.append({"buffer": bname, "dtype": "int32_t(f32bits)"})
    return hits


def _parse_fp32_boundary_annotation(cur_line: str, prev_line: str) -> tuple[bool, dict[str, str] | None, str | None]:
    """Parse and strictly validate `// FP32_BOUNDARY(reason=..., proof=...)` on global `float*` declarations."""
    src_line = cur_line
    m = _FP32_BOUNDARY_TAG_RE.search(cur_line)
    if m is None and prev_line.strip().startswith("//"):
        src_line = prev_line
        m = _FP32_BOUNDARY_TAG_RE.search(prev_line)
    if m is None:
        return False, None, None
    args_str = _extract_balanced_parens(src_line, m.end()) or ""
    if not args_str:
        return True, None, (
            "Bare `FP32_BOUNDARY` rejected: require "
            "`FP32_BOUNDARY(reason=residual_fp32|split_partial|atomic_accum|training_state|host_boundary, proof=<numeric >=20 chars>)`."
        )
    mr = re.search(r"\breason\s*=\s*([A-Za-z0-9_]+)", args_str)
    mp = re.search(r"\bproof\s*=\s*(.+)$", args_str)
    reason = mr.group(1).strip() if mr else ""
    proof = mp.group(1).strip().strip("\"'") if mp else ""
    if reason not in _FP32_BOUNDARY_ALLOWED_REASONS:
        return True, None, (
            f"Invalid `FP32_BOUNDARY` reason `{reason or '<missing>'}` "
            f"(allowed: {', '.join(sorted(_FP32_BOUNDARY_ALLOWED_REASONS))})."
        )
    if len(proof) < 20 or _OZAKI_PLACEHOLDER_PROOF_RE.search(proof) or not re.search(r"\d", proof):
        return True, None, (
            "Invalid `FP32_BOUNDARY` proof: must be >=20 chars, non-placeholder, and cite concrete numeric "
            "BW/precision evidence (e.g. `4B equals int32 Q16 with 0% BW loss and 8.4x faster FFMA`)."
        )
    return True, {"reason": reason, "proof": proof}, None


def _extract_balanced_parens(text: str, start_idx: int) -> str | None:
    """Extract content inside balanced `(...)` starting at `start_idx` (allowing nested math parens like `(I+L)^-1`)."""
    i = start_idx
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text) or text[i] != "(":
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return None


def _parse_ozaki_fp32_boundary_annotation(cur_line: str, prev_line: str) -> tuple[bool, dict[str, str] | None, str | None]:
    """Parse and strictly validate `// OZAKI_FP32_BOUNDARY(reason=..., proof=...)` on declaration or preceding comment line."""
    src_line = cur_line
    m = _OZAKI_BOUNDARY_TAG_RE.search(cur_line)
    if m is None and prev_line.strip().startswith("//"):
        src_line = prev_line
        m = _OZAKI_BOUNDARY_TAG_RE.search(prev_line)
    if m is None:
        return False, None, None
    args_str = _extract_balanced_parens(src_line, m.end()) or ""
    if not args_str:
        return True, None, (
            "Bare `OZAKI_FP32_BOUNDARY` rejected: require "
            "`OZAKI_FP32_BOUNDARY(reason=tri_solve|ozaki_accum|wy_recurrence, proof=<numeric math/SMEM evidence >=20 chars>)`."
        )
    mr = re.search(r"\breason\s*=\s*([A-Za-z0-9_]+)", args_str)
    mp = re.search(r"\bproof\s*=\s*(.+)$", args_str)
    reason = mr.group(1).strip() if mr else ""
    proof = mp.group(1).strip().strip("\"'") if mp else ""
    if reason not in _OZAKI_ALLOWED_REASONS:
        return True, None, (
            f"Invalid `OZAKI_FP32_BOUNDARY` reason `{reason or '<missing>'}` "
            f"(allowed: {', '.join(sorted(_OZAKI_ALLOWED_REASONS))})."
        )
    if len(proof) < 20 or _OZAKI_PLACEHOLDER_PROOF_RE.search(proof) or not re.search(r"\d", proof):
        return True, None, (
            "Invalid `OZAKI_FP32_BOUNDARY` proof: must be >=20 chars, non-placeholder, and cite concrete numeric "
            "math/SMEM evidence (e.g. `cond=73.9 rel_L2=2.6e-7 <=48KB 2CTA/SM`)."
        )
    return True, {"reason": reason, "proof": proof}, None


_SMEM_BYTE_WIDE_TAG_RE = re.compile(r"\bSMEM_BYTE_WIDE_OK\b")
_SMEM_BYTE_WIDE_ALLOWED_REASONS = frozenset({
    "ablation_regression",
    "cold_repack",
    "subbyte_scatter",
    "warp_broadcast_zero_bc",
})


def _parse_smem_byte_wide_annotation(ctx_lines: list[str]) -> tuple[bool, dict[str, str] | None, str | None]:
    """Parse and strictly validate `// SMEM_BYTE_WIDE_OK(reason=..., proof=...)` near a `__global__` kernel."""
    src_line = None
    m = None
    for raw in reversed(ctx_lines):
        if "//" not in raw and "/*" not in raw:
            continue
        hit = _SMEM_BYTE_WIDE_TAG_RE.search(raw)
        if hit is not None:
            src_line = raw
            m = hit
            break
    if m is None or src_line is None:
        return False, None, None
    args_str = _extract_balanced_parens(src_line, m.end()) or ""
    if not args_str:
        return True, None, (
            "Bare `SMEM_BYTE_WIDE_OK` rejected: require "
            "`SMEM_BYTE_WIDE_OK(reason=ablation_regression|cold_repack|subbyte_scatter|warp_broadcast_zero_bc, "
            "proof=<numeric measured evidence >=20 chars>)`."
        )
    mr = re.search(r"\breason\s*=\s*([A-Za-z0-9_]+)", args_str)
    mp = re.search(r"\bproof\s*=\s*(.+)$", args_str)
    reason = mr.group(1).strip() if mr else ""
    proof = mp.group(1).strip().strip("\"'") if mp else ""
    if reason not in _SMEM_BYTE_WIDE_ALLOWED_REASONS:
        return True, None, (
            f"Invalid `SMEM_BYTE_WIDE_OK` reason `{reason or '<missing>'}` "
            f"(allowed: {', '.join(sorted(_SMEM_BYTE_WIDE_ALLOWED_REASONS))})."
        )
    if len(proof) < 20 or _OZAKI_PLACEHOLDER_PROOF_RE.search(proof) or not re.search(r"\d", proof):
        return True, None, (
            "Invalid `SMEM_BYTE_WIDE_OK` proof: must be >=20 chars, non-placeholder, and cite concrete numeric "
            "ablation/profiling evidence (e.g. `packed uint32 write regressed +711ms on sm_89, 0 BC in ncu`)."
        )
    return True, {"reason": reason, "proof": proof}, None


def _scan_smem_fp_line(ln: str) -> list[dict[str, Any]]:
    """Detect `__shared__` FP buffers on a source line and classify tile violations vs small scalar/scale scratch."""
    hits: list[dict[str, Any]] = []
    for m in _SMEM_FP_DECL_RE.finditer(ln):
        is_extern = bool(re.search(r"\bextern\b", m.group("prefix") or ""))
        dtype = m.group("dtype")
        is_float_family = dtype in ("float", "float2", "float4")
        elem_w = 4 if dtype == "float4" else (2 if dtype == "float2" else 1)
        for decl in _split_top_level_commas(m.group("decls")):
            name, dims = _extract_bracket_dims(decl)
            if not name:
                continue
            dim_str = "".join(f"[{d}]" for d in dims)
            full_buf = f"{name}{dim_str}"
            if not is_float_family:
                hits.append({
                    "kind": "error",
                    "error_code": "FP_MAT_SMEM_HALF_OR_FP64",
                    "dtype": dtype,
                    "buffer": full_buf,
                })
                continue
            # Float/float2/float4 shared memory: flag dynamic extern, 2D+ tiles (>64 f32 elems), or 1D >= 256 f32 elems / flattened products
            is_warp_reduce = bool(_SMEM_WARP_REDUCE_NAME_RE.search(name))
            all_dim_nums = [int(x) for d in dims for x in re.findall(r"\b\d+\b", d)]
            is_tile_violation = False
            if is_extern or (len(dims) == 1 and dims[0] == ""):
                is_tile_violation = True
            elif len(dims) >= 2:
                vals = [_estimate_dim_max_int(d) for d in dims]
                if all(v is not None for v in vals):
                    prod = elem_w
                    for v in vals:
                        prod *= int(v)  # type: ignore[arg-type]
                    is_tile_violation = prod > 64
                elif is_warp_reduce and (not all_dim_nums or max(all_dim_nums) <= 32):
                    is_tile_violation = False
                else:
                    is_tile_violation = True
            elif len(dims) == 1:
                est = _estimate_dim_max_int(dims[0])
                if est is not None:
                    is_tile_violation = (est * elem_w) >= 256
                elif is_warp_reduce and (not all_dim_nums or max(all_dim_nums) <= 32):
                    is_tile_violation = False
                else:
                    if "*" in dims[0] or any((n * elem_w) >= 256 for n in all_dim_nums):
                        is_tile_violation = True
            hits.append({
                "kind": "error" if is_tile_violation else "scratch",
                "error_code": "FP_MAT_SMEM_FLOAT_TILE" if is_tile_violation else None,
                "dtype": dtype,
                "buffer": full_buf,
                "is_extern": is_extern,
            })
    for m in _SMEM_HALF_CAST_RE.finditer(ln):
        hits.append({
            "kind": "error",
            "error_code": "FP_MAT_SMEM_HALF_OR_FP64",
            "dtype": m.group(1),
            "buffer": f"cast({m.group(2)})",
        })
    return hits

_READONLY_SCALE_NAME_RE = re.compile(
    r"(?:^d_|_)(?:scale|scales|inv_scale|sign|signs|norm_w|rms_w|weight_s|alpha|beta|a_log|dt_bias|"
    r"rope_cos|rope_sin|freqs|sin_tab|cos_tab|s_inv|"
    r"part_ml|partial|partials|split_?k|split_?kv|lse|loss|grad_norm|lr|atomic|acc_f32|router_w|router_prob|gate_w)(?:$|_|\d)",
    re.I,
)


def _classify_fp_materialization(buf_name: str, snippet: str) -> tuple[str, str, str]:
    rules = (
        (r"d_h\b|d_res|resid|hidden", "FP_MAT_RESIDUAL"),
        (r"logit|prob|vocab|lm_head|d_head|softmax|topk_val|lse", "FP_MAT_LOGITS_HEAD"),
        (r"kv|d_k\b|d_v\b|k_cache|v_cache|state|gdn|ssm|conv_s|recur", "FP_MAT_KV_OR_STATE"),
        (r"gate|d_up|ffn|mlp|qkv|d_o\b|d_out|fp16out|ep_half|gemm|proj|d_y\b|d_c\b", "FP_MAT_GEMM_EPILOGUE"),
        (r"norm|rms|fwht|had|rope|rot|act|d_x\b|d_q\b|silu|swiglu", "FP_MAT_NORM_ACTIVATION"),
    )
    bn = buf_name.lower()
    code = None
    # Match buffer name first so multi-parameter kernel signatures classify each buffer accurately
    for pat, c in rules:
        if re.search(pat, bn):
            code = c
            break
    if code is None:
        sn = snippet.lower()
        for pat, c in rules:
            if re.search(pat, sn):
                code = c
                break
    if code is None:
        code = "FP_MAT_INTERMEDIATE_GENERIC"
    desc, fix = _FP_MAT_REMEDIATION[code]
    return code, desc, fix


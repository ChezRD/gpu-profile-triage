"""AST-based Pure-INT FP materialization, SMEM FP tile, and bitcast-smuggling source analyzer."""
from __future__ import annotations

import re
from typing import Any

from .cuda_ast import (
    AssignExpr,
    CallExpr,
    CastExpr,
    ConstDecl,
    DefineDecl,
    EnumDecl,
    IntBounds,
    ScopeBlock,
    Tok,
    TypeAliasDecl,
    VarDecl,
    _find_matching,
    _find_matching_angle,
    _parse_type_head,
    eval_int_bounds_tokens,
    parse_cpp_tu,
    tokens_to_compact_str,
    union_bounds,
)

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
        "Use 1-copy `INT32` fixed-point or FP32 `Ozaki-2`/`Ozaki-3`/`CRT` (`int8` mantissa slices + shared exponent `(__float_as_uint(x)>>23)&0xFF` -> `3x`/`6x IMMA.S8`) for GDN/SSM state, and packed `uint32_t` INT4/INT5/INT8 (`Q8_0` / hi4+lo1 bitplane) + `BMMA.168256.XOR.POPC` 1-bit sign pre-filter for KV.",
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

_FLOAT_FAMILY = frozenset({"float", "float2", "float4"})
_HALF_FP64_FAMILY = frozenset({
    "__half", "__half2", "half", "half2",
    "__nv_bfloat16", "__nv_bfloat162", "nv_bfloat16", "nv_bfloat162",
    "double", "double2",
})
_GLOBAL_FP_TYPES = frozenset({
    "__half", "half", "__half2", "half2",
    "__nv_bfloat16", "nv_bfloat16", "__nv_bfloat162", "nv_bfloat162",
    "float", "float2", "float4", "double", "double2",
})
_INT32_BITCAST_TYPES = frozenset({"int32_t", "uint32_t", "int", "unsigned", "unsigned int"})
_HOST_POLL_CALLEES = frozenset({
    "usleep", "nanosleep", "sleep_for", "sched_yield",
    "this_thread::yield", "std::this_thread::yield",
})
_SMEM_CAST_TARGET_RE = re.compile(r"^(?:sm[A-Za-z0-9_]*|sx|s_[A-Za-z0-9_]+|sh_[A-Za-z0-9_]+|shared[A-Za-z0-9_]*)$")
_SMEM_WARP_REDUCE_NAME_RE = re.compile(
    r"^(?:sm|s)_(?:red|reduce|warp|bv|best|amax|max|min|sum|ss|am)(?:$|_|\d)",
    re.I,
)
_BITCAST_VAR_NAME_RE = re.compile(r"(?:f32_?bits|fp32_?bits|float_?bits)", re.I)
_MAKE_VEC_RE = re.compile(r"^make_(?:int|uint)[24]$")

_OZAKI_ALLOWED_REASONS = frozenset({"tri_solve", "ozaki_accum", "wy_recurrence"})
_OZAKI_BOUNDARY_TAG_RE = re.compile(r"//[^\n]*\bOZAKI_FP32_BOUNDARY\b")
_FP32_BOUNDARY_ALLOWED_REASONS = frozenset({"residual_fp32", "split_partial", "atomic_accum", "training_state", "host_boundary"})
_FP64_BOUNDARY_ALLOWED_REASONS = frozenset({"atomic_accum", "host_boundary"})
_FP32_BOUNDARY_TAG_RE = re.compile(r"//[^\n]*\b(?<!OZAKI_)FP32_BOUNDARY\b")
_OZAKI_PLACEHOLDER_PROOF_RE = re.compile(r"\b(?:todo|tbd|fixme|placeholder|wip)\b", re.I)
_SMEM_BYTE_WIDE_TAG_RE = re.compile(r"\bSMEM_BYTE_WIDE_OK\b")
_SMEM_BYTE_WIDE_ALLOWED_REASONS = frozenset({
    "ablation_regression",
    "cold_repack",
    "subbyte_scatter",
    "warp_broadcast_zero_bc",
})

_READONLY_SCALE_NAME_RE = re.compile(
    r"(?:^d_|_)(?:scale|scales|inv_scale|sign|signs|norm_w|rms_w|weight_s|alpha|beta|a_log|dt_bias|"
    r"rope_cos|rope_sin|freqs|sin_tab|cos_tab|s_inv|"
    r"part_ml|partial|partials|split_?k|split_?kv|lse|loss|grad_norm|lr|atomic|acc_f32|router_w|router_prob|gate_w)(?:$|_|\d)",
    re.I,
)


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


def _find_annotation_line(raw_lines: list[str], start_line: int, end_line: int, tag_re: re.Pattern[str]) -> tuple[str, re.Match[str]] | None:
    lo = max(1, start_line)
    hi = min(len(raw_lines), max(start_line, end_line))
    for ln_no in range(lo, hi + 1):
        ln = raw_lines[ln_no - 1]
        m = tag_re.search(ln)
        if m is not None:
            return ln, m
    if lo >= 2:
        prev = raw_lines[lo - 2]
        if prev.strip().startswith("//"):
            m = tag_re.search(prev)
            if m is not None:
                return prev, m
    return None


def _parse_strict_annotation(
    tag_name: str,
    src_line: str,
    tag_end: int,
    allowed_reasons: frozenset[str],
    proof_example: str,
) -> tuple[bool, dict[str, str] | None, str | None]:
    args_str = _extract_balanced_parens(src_line, tag_end) or ""
    allowed_csv = "|".join(sorted(allowed_reasons))
    if not args_str:
        return True, None, f"Bare `{tag_name}` rejected: require `{tag_name}(reason={allowed_csv}, proof=<numeric >=20 chars>)`."
    mr = re.search(r"\breason\s*=\s*([A-Za-z0-9_]+)", args_str)
    mp = re.search(r"\bproof\s*=\s*(.+)$", args_str)
    reason = mr.group(1).strip() if mr else ""
    proof = mp.group(1).strip().strip("\"'") if mp else ""
    if reason not in allowed_reasons:
        return True, None, f"Invalid `{tag_name}` reason `{reason or '<missing>'}` (allowed: {', '.join(sorted(allowed_reasons))})."
    if len(proof) < 20 or _OZAKI_PLACEHOLDER_PROOF_RE.search(proof) or not re.search(r"\d", proof):
        return True, None, f"Invalid `{tag_name}` proof: must be >=20 chars, non-placeholder, and cite concrete numeric evidence (e.g. `{proof_example}`)."
    return True, {"reason": reason, "proof": proof}, None


def _parse_fp32_boundary_annotation(raw_lines: list[str], start_line: int, end_line: int) -> tuple[bool, dict[str, str] | None, str | None]:
    """Parse and strictly validate `// FP32_BOUNDARY(reason=..., proof=...)` on global `float*` declarations."""
    hit = _find_annotation_line(raw_lines, start_line, end_line, _FP32_BOUNDARY_TAG_RE)
    if hit is None:
        return False, None, None
    return _parse_strict_annotation(
        "FP32_BOUNDARY", hit[0], hit[1].end(), _FP32_BOUNDARY_ALLOWED_REASONS,
        "4B equals int32 Q16 with 0% BW loss and 8.4x faster FFMA",
    )


def _parse_ozaki_fp32_boundary_annotation(raw_lines: list[str], start_line: int, end_line: int) -> tuple[bool, dict[str, str] | None, str | None]:
    """Parse and strictly validate `// OZAKI_FP32_BOUNDARY(reason=..., proof=...)` on declaration or preceding comment line."""
    hit = _find_annotation_line(raw_lines, start_line, end_line, _OZAKI_BOUNDARY_TAG_RE)
    if hit is None:
        return False, None, None
    return _parse_strict_annotation(
        "OZAKI_FP32_BOUNDARY", hit[0], hit[1].end(), _OZAKI_ALLOWED_REASONS,
        "cond=73.9 rel_L2=2.6e-7 <=48KB 2CTA/SM",
    )


def _parse_smem_byte_wide_annotation(ctx_lines: list[str]) -> tuple[bool, dict[str, str] | None, str | None]:
    """Parse and strictly validate `// SMEM_BYTE_WIDE_OK(reason=..., proof=...)` near a `__global__` kernel."""
    for raw in reversed(ctx_lines):
        if "//" not in raw and "/*" not in raw:
            continue
        hit = _SMEM_BYTE_WIDE_TAG_RE.search(raw)
        if hit is not None:
            return _parse_strict_annotation(
                "SMEM_BYTE_WIDE_OK", raw, hit.end(), _SMEM_BYTE_WIDE_ALLOWED_REASONS,
                "packed uint32 write regressed +711ms on sm_89, 0 BC in ncu",
            )
    return False, None, None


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


def _snippet_for_span(raw_lines: list[str], start_line: int, end_line: int) -> str:
    lo = max(1, start_line)
    hi = min(len(raw_lines), max(start_line, min(end_line, start_line + 3)))
    if lo == hi:
        return raw_lines[lo - 1].strip()[:140]
    return " ".join(ln.strip() for ln in raw_lines[lo - 1 : hi] if ln.strip())[:140]


def _resolve_type(
    base_type: str,
    is_const: bool,
    ptr_depth: int,
    alias_env: dict[str, tuple[str, bool, int]],
) -> tuple[str, bool, int]:
    """Transitively resolve `using`/`typedef` aliases preserving C++ pointee-const semantics."""
    cur_type = base_type
    cur_const = is_const
    cur_ptr = ptr_depth
    seen: set[str] = set()
    while cur_type in alias_env and cur_type not in seen:
        seen.add(cur_type)
        tgt_type, tgt_const, tgt_ptr = alias_env[cur_type]
        cur_const = tgt_const if tgt_ptr > 0 else (cur_const or tgt_const)
        cur_ptr += tgt_ptr
        cur_type = tgt_type
    return cur_type, cur_const, cur_ptr


def _is_memory_write_lhs(lhs_toks: list[Tok]) -> bool:
    if not lhs_toks:
        return False
    # `*reinterpret_cast<...>(...)`, `*(out + i)`, or `*ptr` dereference write
    if lhs_toks[0].kind == "OP" and lhs_toks[0].text == "*":
        if len(lhs_toks) >= 2 and (
            lhs_toks[1].kind == "ID"
            or (lhs_toks[1].kind == "OP" and lhs_toks[1].text == "(")
        ):
            return True
    # `arr[...]`, `obj.arr[...]`, or `((int32_t*)out)[...]`
    if (
        lhs_toks[0].kind == "ID"
        or (lhs_toks[0].kind == "OP" and lhs_toks[0].text == "(")
    ) and any(t.kind == "OP" and t.text == "[" for t in lhs_toks):
        return True
    return False


def _unwrap_single_num(toks: list[Tok], start: int) -> Tok | None:
    """Return the NUM token at `start`, unwrapping any balanced enclosing parentheses like `(0)`."""
    i = start
    n = len(toks)
    depth = 0
    while i < n and toks[i].kind == "OP" and toks[i].text == "(":
        depth += 1
        i += 1
    if i >= n or toks[i].kind != "NUM":
        return None
    num_tok = toks[i]
    i += 1
    while depth > 0:
        if i >= n or toks[i].kind != "OP" or toks[i].text != ")":
            return None
        depth -= 1
        i += 1
    return num_tok


def _is_bit_trick_tail(toks: list[Tok], after_idx: int) -> bool:
    """Return True if the token immediately following `__float_as_{int,uint}(...)` is a real register bit-trick op (not identity `& 0xFFFFFFFFu` / `^ 0` / `>> 0`)."""
    i = after_idx
    n = len(toks)
    while i < n and toks[i].kind == "OP" and toks[i].text == ")":
        i += 1
    if i >= n:
        return False
    t = toks[i]
    nxt_num = _unwrap_single_num(toks, i + 1) if i + 1 < n else None
    if t.kind == "OP" and t.text in (">>", "<<", "^"):
        if nxt_num is not None:
            try:
                if int(nxt_num.text.replace("'", "").rstrip("uUlL"), 0) == 0:
                    return False
            except ValueError:
                pass
        return True
    if t.kind == "OP" and t.text == "&":
        if nxt_num is not None:
            try:
                if int(nxt_num.text.replace("'", "").rstrip("uUlL"), 0) in (0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF):
                    return False
            except ValueError:
                pass
        return True
    if t.kind == "OP" and t.text == "|" and nxt_num is not None and nxt_num.text.lower().startswith("0x"):
        try:
            if int(nxt_num.text.replace("'", "").rstrip("uUlL"), 0) == 0:
                return False
        except ValueError:
            pass
        return True
    if t.kind == "OP" and t.text == "-" and nxt_num is not None and nxt_num.text.lower().startswith("0x4b"):
        return True
    return False


def _rhs_has_raw_float_bitcast_smuggle(rhs_toks: list[Tok], smuggled_vars: set[str] | None = None) -> bool:
    """AST check: detect raw `__float_as_{int,uint}(...)` storage smuggling (incl. C-casts & smuggled locals) on an assignment RHS."""
    n = len(rhs_toks)
    smug = smuggled_vars or set()

    def _scan_expr(start: int, end: int) -> bool:
        # Strip outer parens and leading C-style casts `(uint32_t)expr`
        while start < end and rhs_toks[start].kind == "OP" and rhs_toks[start].text == "(":
            m_end = _find_matching(rhs_toks, start, "(", ")")
            if m_end == end - 1:
                start += 1
                end -= 1
                continue
            if m_end < end - 1 and _parse_type_head(rhs_toks[start + 1 : m_end], 0) is not None:
                start = m_end + 1
                continue
            break
        if start >= end:
            return False

        # Check top-level ternary `cond ? t_expr : f_expr`
        p_d = b_d = a_d = 0
        q_idx = -1
        for k in range(start, end):
            tk = rhs_toks[k]
            if tk.kind == "OP":
                if tk.text == "(":
                    p_d += 1
                elif tk.text == ")":
                    p_d = max(0, p_d - 1)
                elif tk.text == "[":
                    b_d += 1
                elif tk.text == "]":
                    b_d = max(0, b_d - 1)
                elif tk.text == "<" and p_d == 0 and b_d == 0:
                    a_d += 1
                elif tk.text == ">" and p_d == 0 and b_d == 0 and a_d > 0:
                    a_d -= 1
                elif tk.text == "?" and p_d == 0 and b_d == 0 and a_d == 0:
                    q_idx = k
                    break
        if q_idx != -1:
            # Find matching `:` at depth 0
            q_nested = 0
            p_d = b_d = 0
            c_idx = -1
            for k in range(q_idx + 1, end):
                tk = rhs_toks[k]
                if tk.kind == "OP":
                    if tk.text == "(":
                        p_d += 1
                    elif tk.text == ")":
                        p_d = max(0, p_d - 1)
                    elif tk.text == "[":
                        b_d += 1
                    elif tk.text == "]":
                        b_d = max(0, b_d - 1)
                    elif p_d == 0 and b_d == 0:
                        if tk.text == "?":
                            q_nested += 1
                        elif tk.text == ":":
                            if q_nested == 0:
                                c_idx = k
                                break
                            q_nested -= 1
            if c_idx != -1:
                return _scan_expr(q_idx + 1, c_idx) or _scan_expr(c_idx + 1, end)

        first = rhs_toks[start]
        # Direct reference to a tracked local smuggled variable (`const uint32_t tmp = __float_as_uint(x);` or `tmp ^ 0`)
        if first.kind == "ID" and first.text in smug:
            if start + 1 == end or not _is_bit_trick_tail(rhs_toks[:end], start + 1):
                return True
            return False
        # Direct `__float_as_int(...)` / `__float_as_uint(...)`
        if (
            first.kind == "ID"
            and first.text in ("__float_as_int", "__float_as_uint")
            and start + 1 < end
            and rhs_toks[start + 1].kind == "OP"
            and rhs_toks[start + 1].text == "("
        ):
            close_p = _find_matching(rhs_toks, start + 1, "(", ")")
            if close_p < end and not _is_bit_trick_tail(rhs_toks[:end], close_p + 1):
                return True
            return False

        # `static_cast<T>(expr)`
        if (
            first.kind == "ID"
            and first.text == "static_cast"
            and start + 1 < end
            and rhs_toks[start + 1].kind == "OP"
            and rhs_toks[start + 1].text == "<"
        ):
            end_a = _find_matching_angle(rhs_toks, start + 1)
            if end_a != -1 and end_a + 1 < end and rhs_toks[end_a + 1].kind == "OP" and rhs_toks[end_a + 1].text == "(":
                close_p = _find_matching(rhs_toks, end_a + 1, "(", ")")
                if close_p < end and not _is_bit_trick_tail(rhs_toks[:end], close_p + 1):
                    return _scan_expr(end_a + 2, close_p)
            return False

        # `make_int2/4(...)` / `make_uint2/4(...)`
        if (
            first.kind == "ID"
            and _MAKE_VEC_RE.match(first.text)
            and start + 1 < end
            and rhs_toks[start + 1].kind == "OP"
            and rhs_toks[start + 1].text == "("
        ):
            close_p = _find_matching(rhs_toks, start + 1, "(", ")")
            # Split top-level args inside `make_uint4(...)`
            arg_start = start + 2
            p_d = b_d = 0
            for k in range(start + 2, min(close_p, end)):
                tk = rhs_toks[k]
                if tk.kind == "OP":
                    if tk.text == "(":
                        p_d += 1
                    elif tk.text == ")":
                        p_d = max(0, p_d - 1)
                    elif tk.text == "[":
                        b_d += 1
                    elif tk.text == "]":
                        b_d = max(0, b_d - 1)
                    elif tk.text == "," and p_d == 0 and b_d == 0:
                        if _scan_expr(arg_start, k):
                            return True
                        arg_start = k + 1
            return _scan_expr(arg_start, min(close_p, end))

        return False

    return _scan_expr(0, n)


def _extract_malloc_arg0_name(arg0: list[Tok]) -> str:
    """Extract buffer name from `cudaMalloc` 1st argument (handles `&ptr`, `(void**)&ptr`, `reinterpret_cast<void**>(&s.p)`)."""
    toks = list(arg0)
    changed = True
    while changed and toks:
        changed = False
        # Strip outer parens
        if toks[0].kind == "OP" and toks[0].text == "(":
            end_p = _find_matching(toks, 0, "(", ")")
            if end_p == len(toks) - 1:
                toks = toks[1:-1]
                changed = True
                continue
            # C-style cast `(void**)&ptr`
            toks = toks[end_p + 1 :]
            changed = True
            continue
        if toks[0].kind == "ID" and toks[0].text in ("reinterpret_cast", "static_cast") and len(toks) >= 2 and toks[1].text == "<":
            end_a = _find_matching_angle(toks, 1)
            if end_a != -1 and end_a + 1 < len(toks) and toks[end_a + 1].text == "(":
                end_p = _find_matching(toks, end_a + 1, "(", ")")
                toks = toks[end_a + 2 : end_p]
                changed = True
                continue
        if toks[0].kind == "OP" and toks[0].text == "&":
            toks = toks[1:]
            changed = True
            continue
    return "".join(t.text for t in toks if t.kind == "ID" or t.text in (".", "->"))


def _extract_sizeof_types(toks: list[Tok]) -> list[tuple[str, int]]:
    """Find all `sizeof(Type)` occurrences in a token slice. Returns list of `(base_type, ptr_depth)`."""
    found: list[tuple[str, int]] = []
    i = 0
    n = len(toks)
    while i < n:
        if toks[i].kind == "ID" and toks[i].text == "sizeof" and i + 1 < n and toks[i + 1].kind == "OP" and toks[i + 1].text == "(":
            end_p = _find_matching(toks, i + 1, "(", ")")
            inner = toks[i + 2 : end_p]
            head = _parse_type_head(inner, 0)
            if head is not None:
                _, _, tname, nxt = head
                ptr_d = sum(1 for x in inner[nxt:] if x.kind == "OP" and x.text == "*")
                found.append((tname, ptr_d))
            i = end_p + 1
            continue
        i += 1
    return found


def scan_fp_ast(
    src: str,
    raw_lines: list[str],
    rel: str,
    out: dict[str, Any],
    seen_fp: set[tuple[str, str]],
    verified_fp32_names: set[tuple[str, str]],
) -> None:
    """Walk the C++/CUDA AST of a file to audit FP buffers, SMEM FP tiles, bitcast smuggling, and host polling."""
    tu = parse_cpp_tu(src)
    const_scopes: list[dict[str, IntBounds | None]] = [{}]
    alias_scopes: list[dict[str, tuple[str, bool, int]]] = [{}]
    smuggled_var_scopes: list[set[str]] = [set()]
    cur_fn_name: list[str] = ["<tu>"]
    fn_float_errs: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def _merged_consts() -> dict[str, IntBounds | None]:
        merged: dict[str, IntBounds | None] = {}
        for sc in const_scopes:
            merged.update(sc)
        return merged

    def _merged_aliases() -> dict[str, tuple[str, bool, int]]:
        merged: dict[str, tuple[str, bool, int]] = {}
        for sc in alias_scopes:
            merged.update(sc)
        return merged

    def _bind_const(scope: dict[str, IntBounds | None], name: str, val: IntBounds | None) -> None:
        if name in scope:
            scope[name] = union_bounds(scope[name], val)
        else:
            scope[name] = val

    def _handle_var(v: VarDecl) -> None:
        aliases = _merged_aliases()
        consts = _merged_consts()
        r_type, r_const, r_ptr = _resolve_type(v.base_type, v.is_pointee_const, v.ptr_depth, aliases)
        snip = _snippet_for_span(raw_lines, v.line, v.end_line)

        # 1. `__shared__` FP buffers & tiles
        if "__shared__" in v.storage_quals and r_ptr == 0 and (r_type in _FLOAT_FAMILY or r_type in _HALF_FP64_FAMILY):
            dim_strs = [tokens_to_compact_str(d) for d in v.array_dims]
            full_buf = v.name + "".join(f"[{ds}]" for ds in dim_strs)
            key = (rel, f"smem:{cur_fn_name[-1]}:{v.line}:{r_type}:{full_buf}")
            if key in seen_fp:
                return
            seen_fp.add(key)
            is_extern = "extern" in v.storage_quals
            if r_type not in _FLOAT_FAMILY:
                code = "FP_MAT_SMEM_HALF_OR_FP64"
                desc, fix = _FP_MAT_REMEDIATION[code]
                has_tag, _, _ = _parse_ozaki_fp32_boundary_annotation(raw_lines, v.line, v.end_line)
                if has_tag:
                    desc = f"{desc} (`OZAKI_FP32_BOUNDARY` is forbidden on half/bf16/fp64 or unbounded extern __shared__ float)"
                out["fp_materialization_errors"].append({
                    "error_code": code,
                    "storage": "shared",
                    "file": rel,
                    "line": v.line,
                    "buffer": full_buf,
                    "dtype": r_type,
                    "description": desc,
                    "math_int_fix": fix,
                    "snippet": snip,
                })
                return

            elem_w = 4 if r_type == "float4" else (2 if r_type == "float2" else 1)
            is_warp_reduce = bool(_SMEM_WARP_REDUCE_NAME_RE.search(v.name))
            all_dim_nums: list[int] = []
            for dtoks in v.array_dims:
                for tk in dtoks:
                    if tk.kind == "NUM":
                        try:
                            all_dim_nums.append(int(tk.text.replace("'", "").rstrip("uUlL"), 0))
                        except ValueError:
                            pass

            is_tile_violation = False
            if is_extern or (len(v.array_dims) == 1 and not v.array_dims[0]):
                is_tile_violation = True
            elif len(v.array_dims) >= 2:
                vals: list[int | None] = []
                for dtoks in v.array_dims:
                    b = eval_int_bounds_tokens(dtoks, consts, aliases)
                    vals.append(b[1] if (b is not None and b[1] >= 0) else None)
                if all(x is not None for x in vals):
                    prod = elem_w
                    for x in vals:
                        prod *= int(x)  # type: ignore[arg-type]
                    is_tile_violation = prod > 64
                elif is_warp_reduce and (not all_dim_nums or max(all_dim_nums) <= 32):
                    is_tile_violation = False
                else:
                    is_tile_violation = True
            elif len(v.array_dims) == 1:
                b = eval_int_bounds_tokens(v.array_dims[0], consts, aliases)
                est = b[1] if (b is not None and b[1] >= 0) else None
                if est is not None:
                    is_tile_violation = (est * elem_w) >= 256
                elif is_warp_reduce and (not all_dim_nums or max(all_dim_nums) <= 32):
                    is_tile_violation = False
                else:
                    # Fail-closed on unresolved 1D __shared__ float dimensions (e.g. `sm[N]`, `sm[A+B]`)
                    is_tile_violation = True

            if is_tile_violation:
                code = "FP_MAT_SMEM_FLOAT_TILE"
                desc, fix = _FP_MAT_REMEDIATION[code]
                has_tag, parsed_oz, oz_err = _parse_ozaki_fp32_boundary_annotation(raw_lines, v.line, v.end_line)
                if not is_extern and parsed_oz is not None:
                    out["verified_ozaki_fp32_boundaries"].append({
                        "file": rel,
                        "line": v.line,
                        "buffer": full_buf,
                        "dtype": r_type,
                        "reason": parsed_oz["reason"],
                        "proof": parsed_oz["proof"],
                        "snippet": snip,
                    })
                    return
                if has_tag:
                    if is_extern:
                        desc = f"{desc} (`OZAKI_FP32_BOUNDARY` is forbidden on half/bf16/fp64 or unbounded extern __shared__ float)"
                    elif oz_err:
                        desc = f"{desc} ({oz_err})"
                out["fp_materialization_errors"].append({
                    "error_code": code,
                    "storage": "shared",
                    "file": rel,
                    "line": v.line,
                    "buffer": full_buf,
                    "dtype": r_type,
                    "description": desc,
                    "math_int_fix": fix,
                    "snippet": snip,
                })
            else:
                out["source_smem_fp_scratch"].append({
                    "file": rel,
                    "line": v.line,
                    "buffer": full_buf,
                    "dtype": r_type,
                    "snippet": snip,
                })
            return

        # 2. Mutable global/device FP pointer declarations (`d_*`)
        if r_ptr >= 1 and r_type in _GLOBAL_FP_TYPES and not r_const and v.name.startswith("d_"):
            key = (rel, f"var:{cur_fn_name[-1]}:{v.line}:{r_type}:{v.name}")
            if key not in seen_fp:
                seen_fp.add(key)
                out["source_fp_buffers"].append({
                    "file": rel,
                    "line": v.line,
                    "buffer": v.name,
                    "dtype": r_type,
                    "snippet": snip,
                })
                if not _READONLY_SCALE_NAME_RE.search(v.name):
                    has_f32_tag, parsed_f32, f32_err = _parse_fp32_boundary_annotation(raw_lines, v.line, v.end_line)
                    dtype_ok = (
                        r_type == "float"
                        or (r_type == "double" and parsed_f32 is not None and parsed_f32["reason"] in _FP64_BOUNDARY_ALLOWED_REASONS)
                    )
                    scoped_key = (rel, f"{cur_fn_name[-1]}:{r_type}:{v.name}")
                    if (dtype_ok and parsed_f32 is not None) or (r_type in ("float", "double") and scoped_key in verified_fp32_names):
                        if parsed_f32 is not None:
                            verified_fp32_names.add(scoped_key)
                            out["verified_fp32_boundaries"].append({
                                "file": rel,
                                "line": v.line,
                                "buffer": v.name,
                                "dtype": r_type,
                                "reason": parsed_f32["reason"],
                                "proof": parsed_f32["proof"],
                                "snippet": snip,
                            })
                        return
                    code, desc, fix = _classify_fp_materialization(v.name, snip)
                    if has_f32_tag:
                        if r_type == "double" and parsed_f32 is not None:
                            desc = f"{desc} (`FP32_BOUNDARY` on double* is only allowed for reason=atomic_accum|host_boundary; use int8/int4 or float* otherwise)"
                        elif r_type not in ("float", "double"):
                            desc = f"{desc} (`FP32_BOUNDARY` is forbidden on half/bf16/vector-FP; use int8/int4 or honest float*)"
                        elif f32_err:
                            desc = f"{desc} ({f32_err})"
                    err_rec = {
                        "error_code": code,
                        "file": rel,
                        "line": v.line,
                        "buffer": v.name,
                        "dtype": r_type,
                        "description": desc,
                        "math_int_fix": fix,
                        "snippet": snip,
                    }
                    out["fp_materialization_errors"].append(err_rec)
                    if r_type in ("float", "double"):
                        fn_float_errs.setdefault((cur_fn_name[-1], f"{r_type}:{v.name}"), []).append(err_rec)

        # Track local scalar initialized via raw `__float_as_{int,uint}` so `uint32_t tmp = __float_as_uint(x); out[i] = tmp;` is caught
        all_smug_now = {nm for sc in smuggled_var_scopes for nm in sc}
        if r_ptr == 0 and not v.array_dims and v.init_tokens and _rhs_has_raw_float_bitcast_smuggle(v.init_tokens, all_smug_now):
            smuggled_var_scopes[-1].add(v.name)

        # 3. Bitcast-named int32/uint32 pointer smuggling (`d_out_f32bits`, etc.)
        if r_ptr >= 1 and r_type in _INT32_BITCAST_TYPES and _BITCAST_VAR_NAME_RE.search(v.name):
            key = (rel, f"bitcast:{v.line}:{v.name}")
            if key not in seen_fp:
                seen_fp.add(key)
                desc, fix = _FP_MAT_REMEDIATION["FP_BITCAST_STORAGE_SMUGGLING"]
                out["fp_materialization_errors"].append({
                    "error_code": "FP_BITCAST_STORAGE_SMUGGLING",
                    "file": rel,
                    "line": v.line,
                    "buffer": v.name,
                    "dtype": "int32_t(f32bits)",
                    "description": desc,
                    "math_int_fix": fix,
                    "snippet": snip,
                })

    def _handle_call(c: CallExpr) -> None:
        snip = _snippet_for_span(raw_lines, c.line, c.line + 2)
        if c.callee in _HOST_POLL_CALLEES or c.callee.endswith("::sleep_for"):
            out["host_polling_loops"].append({"file": rel, "line": c.line, "snippet": raw_lines[c.line - 1].strip()[:140]})
            return
        _malloc_leaf = c.callee.rsplit("::", 1)[-1]
        if _malloc_leaf in ("cudaMalloc", "cudaMallocAsync", "cudaMallocManaged", "cudaMallocPitch") and len(c.args) >= 2:
            bname = _extract_malloc_arg0_name(c.args[0])
            if not bname:
                return
            aliases = _merged_aliases()
            end_line = c.args[-1][-1].line if c.args[-1] else c.line
            size_toks = [tk for arg_i in c.args[1:] for tk in arg_i]
            for raw_t, raw_ptr in _extract_sizeof_types(size_toks):
                r_type, _, r_ptr = _resolve_type(raw_t, False, raw_ptr, aliases)
                if r_ptr != 0 or r_type not in _GLOBAL_FP_TYPES:
                    continue
                leaf_name = re.split(r"[.\->]+", bname)[-1]
                key = (rel, f"malloc:{cur_fn_name[-1]}:{c.line}:{bname}")
                if key in seen_fp or _READONLY_SCALE_NAME_RE.search(bname):
                    continue
                seen_fp.add(key)
                has_f32_tag, parsed_f32, f32_err = _parse_fp32_boundary_annotation(raw_lines, c.line, end_line)
                dtype_ok = (
                    r_type == "float"
                    or (r_type == "double" and parsed_f32 is not None and parsed_f32["reason"] in _FP64_BOUNDARY_ALLOWED_REASONS)
                )
                scoped_key = (rel, f"{cur_fn_name[-1]}:{r_type}:{leaf_name}")
                if (dtype_ok and parsed_f32 is not None) or (r_type in ("float", "double") and scoped_key in verified_fp32_names):
                    if parsed_f32 is not None:
                        verified_fp32_names.add(scoped_key)
                        out["verified_fp32_boundaries"].append({
                            "file": rel,
                            "line": c.line,
                            "buffer": f"malloc:{bname}",
                            "dtype": r_type,
                            "reason": parsed_f32["reason"],
                            "proof": parsed_f32["proof"],
                            "snippet": snip,
                        })
                        to_drop = {id(e) for e in fn_float_errs.pop((cur_fn_name[-1], f"{r_type}:{leaf_name}"), [])}
                        if to_drop:
                            out["fp_materialization_errors"] = [
                                e for e in out["fp_materialization_errors"] if id(e) not in to_drop
                            ]
                    continue
                code, desc, fix = _classify_fp_materialization(bname, snip)
                if has_f32_tag:
                    if r_type == "double" and parsed_f32 is not None:
                        desc = f"{desc} (`FP32_BOUNDARY` on double* is only allowed for reason=atomic_accum|host_boundary; use int8/int4 or float* otherwise)"
                    elif r_type not in ("float", "double"):
                        desc = f"{desc} (`FP32_BOUNDARY` is forbidden on half/bf16/vector-FP; use int8/int4 or honest float*)"
                    elif f32_err:
                        desc = f"{desc} ({f32_err})"
                out["fp_materialization_errors"].append({
                    "error_code": code,
                    "file": rel,
                    "line": c.line,
                    "buffer": bname,
                    "dtype": r_type,
                    "description": f"{desc} (cudaMalloc sizeof({r_type}))",
                    "math_int_fix": fix,
                    "snippet": snip,
                })

    def _handle_cast(c: CastExpr) -> None:
        if c.cast_kind != "reinterpret_cast" or c.target_ptr_depth < 1 or c.target_is_const:
            return
        aliases = _merged_aliases()
        r_type, r_const, r_ptr = _resolve_type(c.target_type, c.target_is_const, c.target_ptr_depth, aliases)
        if r_const or r_ptr < 1 or r_type not in _HALF_FP64_FAMILY:
            return
        # Extract target SMEM identifier from `arg_tokens` (skip leading `&`)
        arg_toks = c.arg_tokens
        idx = 0
        while idx < len(arg_toks) and arg_toks[idx].kind == "OP" and arg_toks[idx].text in ("&", "("):
            idx += 1
        if idx >= len(arg_toks) or arg_toks[idx].kind != "ID":
            return
        target_id = arg_toks[idx].text
        if not _SMEM_CAST_TARGET_RE.match(target_id):
            return
        buf = f"cast({target_id})"
        key = (rel, f"smem_cast:{cur_fn_name[-1]}:{c.line}:{r_type}:{buf}")
        if key in seen_fp:
            return
        seen_fp.add(key)
        code = "FP_MAT_SMEM_HALF_OR_FP64"
        desc, fix = _FP_MAT_REMEDIATION[code]
        out["fp_materialization_errors"].append({
            "error_code": code,
            "storage": "shared",
            "file": rel,
            "line": c.line,
            "buffer": buf,
            "dtype": r_type,
            "description": desc,
            "math_int_fix": fix,
            "snippet": _snippet_for_span(raw_lines, c.line, c.line + 2),
        })

    def _handle_assign(a: AssignExpr) -> None:
        all_smuggled = {nm for sc in smuggled_var_scopes for nm in sc}
        if not _is_memory_write_lhs(a.lhs_tokens):
            # Track scalar local reassignment `tmp = __float_as_uint(x);`
            if len(a.lhs_tokens) == 1 and a.lhs_tokens[0].kind == "ID":
                if _rhs_has_raw_float_bitcast_smuggle(a.rhs_tokens, all_smuggled):
                    smuggled_var_scopes[-1].add(a.lhs_tokens[0].text)
            return
        if not _rhs_has_raw_float_bitcast_smuggle(a.rhs_tokens, all_smuggled):
            return
        bname = "".join(t.text for t in a.lhs_tokens)[:48]
        key = (rel, f"bitcast:{a.line}:{bname}")
        if key in seen_fp:
            return
        seen_fp.add(key)
        desc, fix = _FP_MAT_REMEDIATION["FP_BITCAST_STORAGE_SMUGGLING"]
        out["fp_materialization_errors"].append({
            "error_code": "FP_BITCAST_STORAGE_SMUGGLING",
            "file": rel,
            "line": a.line,
            "buffer": bname,
            "dtype": "int32_t(f32bits)",
            "description": desc,
            "math_int_fix": fix,
            "snippet": _snippet_for_span(raw_lines, a.line, a.line + 2),
        })

    def _walk_scope(blk: ScopeBlock) -> tuple[dict[str, IntBounds | None], dict[str, tuple[str, bool, int]]]:
        local_consts: dict[str, IntBounds | None] = {}
        local_aliases: dict[str, tuple[str, bool, int]] = {}
        for tp in blk.template_params:
            local_consts[tp] = None
        const_scopes.append(local_consts)
        alias_scopes.append(local_aliases)
        smuggled_var_scopes.append(set())
        pushed_fn = False
        if blk.kind == "function":
            cur_fn_name.append(blk.name or f"<fn@{blk.line}>")
            pushed_fn = True
        try:
            for p in blk.params:
                _handle_var(p)
            for item in blk.items:
                if isinstance(item, DefineDecl):
                    val = eval_int_bounds_tokens(item.expr_tokens, _merged_consts(), _merged_aliases())
                    _bind_const(const_scopes[0], item.name, val)
                elif isinstance(item, TypeAliasDecl):
                    r_t, r_c, r_p = _resolve_type(item.target_type, item.is_const, item.ptr_depth, _merged_aliases())
                    local_aliases[item.name] = (r_t, r_c, r_p)
                elif isinstance(item, ConstDecl):
                    val = eval_int_bounds_tokens(item.expr_tokens, _merged_consts(), _merged_aliases())
                    _bind_const(local_consts, item.name, val)
                    all_smug_c = {nm for sc in smuggled_var_scopes for nm in sc}
                    if _rhs_has_raw_float_bitcast_smuggle(item.expr_tokens, all_smug_c):
                        smuggled_var_scopes[-1].add(item.name)
                elif isinstance(item, EnumDecl):
                    next_v: IntBounds | None = (0, 0)
                    for ei in item.items:
                        if ei.expr_tokens is not None:
                            val = eval_int_bounds_tokens(ei.expr_tokens, _merged_consts(), _merged_aliases())
                        else:
                            val = next_v
                        _bind_const(local_consts, ei.name, val)
                        if item.name:
                            _bind_const(local_consts, f"{item.name}::{ei.name}", val)
                        next_v = (val[0] + 1, val[1] + 1) if val is not None else None
                elif isinstance(item, VarDecl):
                    _handle_var(item)
                elif isinstance(item, CallExpr):
                    _handle_call(item)
                elif isinstance(item, CastExpr):
                    _handle_cast(item)
                elif isinstance(item, AssignExpr):
                    _handle_assign(item)
                elif isinstance(item, ScopeBlock):
                    child_consts, child_aliases = _walk_scope(item)
                    if item.kind in ("record", "namespace") and item.name:
                        for ck, cv in child_consts.items():
                            _bind_const(local_consts, f"{item.name}::{ck}", cv)
                        for ak, av in child_aliases.items():
                            local_aliases[f"{item.name}::{ak}"] = av
        finally:
            if pushed_fn:
                cur_fn_name.pop()
            smuggled_var_scopes.pop()
            const_scopes.pop()
            alias_scopes.pop()
        return local_consts, local_aliases

    _walk_scope(tu)

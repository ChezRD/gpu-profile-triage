"""Token-slice matching and conservative integer-interval `constexpr` evaluator."""
from __future__ import annotations

from .types import _INT_BASE_TYPES, _SIZEOF_TYPES, IntBounds, Tok

# Token-slice helpers + conservative integer interval constexpr evaluator
# ---------------------------------------------------------------------------

def _find_matching(toks: list[Tok], open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for k in range(open_idx, len(toks)):
        if toks[k].kind == "OP":
            if toks[k].text == open_ch:
                depth += 1
            elif toks[k].text == close_ch:
                depth -= 1
                if depth == 0:
                    return k
    return len(toks)


def _find_matching_angle(toks: list[Tok], open_idx: int) -> int:
    depth = 0
    p_depth = 0
    for k in range(open_idx, len(toks)):
        t = toks[k]
        if t.kind == "OP":
            if t.text == "(":
                p_depth += 1
            elif t.text == ")":
                p_depth = max(0, p_depth - 1)
            elif p_depth == 0:
                if t.text == "<":
                    depth += 1
                elif t.text == ">":
                    depth -= 1
                    if depth == 0:
                        return k
                elif t.text == ">>":
                    depth -= 2
                    if depth <= 0:
                        return k
                elif t.text in (";", "{", "}"):
                    return -1
    return -1


def _parse_type_head(toks: list[Tok], start: int) -> tuple[tuple[str, ...], bool, str, int] | None:
    """Extract `(quals, is_const, base_type, next_idx)` from a `sizeof(...)` inner token slice."""
    n = len(toks)
    i = start
    is_const = False
    while i < n and toks[i].kind == "ID" and toks[i].text in ("const", "volatile", "struct", "class", "typename"):
        if toks[i].text == "const":
            is_const = True
        i += 1
    if i >= n or toks[i].kind != "ID":
        return None
    parts = [toks[i].text]
    i += 1
    while i + 1 < n and toks[i].kind == "OP" and toks[i].text == "::" and toks[i + 1].kind == "ID":
        parts.extend(("::", toks[i + 1].text))
        i += 2
    if i < n and toks[i].kind == "ID" and parts == ["unsigned"] and toks[i].text in ("int", "long", "short", "char"):
        parts = [f"unsigned {toks[i].text}"]
        i += 1
    return ((), is_const, "".join(parts), i)


def union_bounds(a: IntBounds | None, b: IntBounds | None) -> IntBounds | None:
    if a is None or b is None:
        return None
    return (min(a[0], b[0]), max(a[1], b[1]))


def eval_int_bounds_tokens(
    tokens: list[Tok],
    const_env: dict[str, IntBounds | None] | None = None,
    type_aliases: dict[str, tuple[str, bool, int]] | None = None,
) -> IntBounds | None:
    """Evaluate a conservative integer interval `(lo, hi)` over a token slice (fail-closed -> None)."""
    if not tokens:
        return None
    env = const_env or {}
    aliases = type_aliases or {}
    idx = 0
    n = len(tokens)

    def peek() -> Tok | None:
        return tokens[idx] if idx < n else None

    def consume() -> Tok:
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def is_op(op: str) -> bool:
        t = peek()
        return t is not None and t.kind == "OP" and t.text == op

    def exact(b: IntBounds | None) -> int | None:
        return b[0] if (b is not None and b[0] == b[1]) else None

    def parse_ternary() -> IntBounds | None:
        cond = parse_lor()
        if is_op("?"):
            consume()
            t_val = parse_ternary()
            if not is_op(":"):
                return None
            consume()
            f_val = parse_ternary()
            ce = exact(cond)
            if ce is not None:
                return t_val if ce != 0 else f_val
            return union_bounds(t_val, f_val)
        return cond

    def parse_lor() -> IntBounds | None:
        left = parse_land()
        while is_op("||"):
            consume()
            right = parse_land()
            le, re_ = exact(left), exact(right)
            left = (1 if (le or re_) else 0, 1 if (le or re_) else 0) if (le is not None and re_ is not None) else None
        return left

    def parse_land() -> IntBounds | None:
        left = parse_bitor()
        while is_op("&&"):
            consume()
            right = parse_bitor()
            le, re_ = exact(left), exact(right)
            left = (1 if (le and re_) else 0, 1 if (le and re_) else 0) if (le is not None and re_ is not None) else None
        return left

    def parse_bitor() -> IntBounds | None:
        left = parse_bitxor()
        while is_op("|"):
            consume()
            right = parse_bitxor()
            le, re_ = exact(left), exact(right)
            left = (le | re_, le | re_) if (le is not None and re_ is not None) else None
        return left

    def parse_bitxor() -> IntBounds | None:
        left = parse_bitand()
        while is_op("^"):
            consume()
            right = parse_bitand()
            le, re_ = exact(left), exact(right)
            left = (le ^ re_, le ^ re_) if (le is not None and re_ is not None) else None
        return left

    def parse_bitand() -> IntBounds | None:
        left = parse_eq()
        while is_op("&"):
            consume()
            right = parse_eq()
            le, re_ = exact(left), exact(right)
            left = (le & re_, le & re_) if (le is not None and re_ is not None) else None
        return left

    def parse_eq() -> IntBounds | None:
        left = parse_rel()
        while is_op("==") or is_op("!="):
            op = consume().text
            right = parse_rel()
            le, re_ = exact(left), exact(right)
            if le is not None and re_ is not None:
                v = int((le == re_) if op == "==" else (le != re_))
                left = (v, v)
            else:
                left = None
        return left

    def parse_rel() -> IntBounds | None:
        left = parse_shift()
        while is_op("<") or is_op("<=") or is_op(">") or is_op(">="):
            op = consume().text
            right = parse_shift()
            le, re_ = exact(left), exact(right)
            if le is not None and re_ is not None:
                v = int(le < re_ if op == "<" else le <= re_ if op == "<=" else le > re_ if op == ">" else le >= re_)
                left = (v, v)
            else:
                left = None
        return left

    def parse_shift() -> IntBounds | None:
        left = parse_add()
        while is_op("<<") or is_op(">>"):
            op = consume().text
            right = parse_add()
            if left is not None and right is not None and 0 <= right[0] <= right[1] <= 30 and left[0] >= 0:
                left = (left[0] << right[0], left[1] << right[1]) if op == "<<" else (left[0] >> right[1], left[1] >> right[0])
            else:
                left = None
        return left

    def parse_add() -> IntBounds | None:
        left = parse_mul()
        while is_op("+") or is_op("-"):
            op = consume().text
            right = parse_mul()
            if left is not None and right is not None:
                left = (left[0] + right[0], left[1] + right[1]) if op == "+" else (left[0] - right[1], left[1] - right[0])
            else:
                left = None
        return left

    def parse_mul() -> IntBounds | None:
        left = parse_unary()
        while is_op("*") or is_op("/") or is_op("%"):
            op = consume().text
            right = parse_unary()
            if left is not None and right is not None:
                if op == "*":
                    prods = (left[0] * right[0], left[0] * right[1], left[1] * right[0], left[1] * right[1])
                    left = (min(prods), max(prods))
                elif op == "/" and right[0] > 0 and left[0] >= 0:
                    left = (left[0] // right[1], left[1] // right[0])
                elif op == "%" and right[0] > 0 and left[0] >= 0:
                    le, re_ = exact(left), exact(right)
                    left = (le % re_, le % re_) if (le is not None and re_ is not None) else (0, right[1] - 1)
                else:
                    left = None
            else:
                left = None
        return left

    def parse_unary() -> IntBounds | None:
        if is_op("+") or is_op("-") or is_op("~") or is_op("!"):
            op = consume().text
            val = parse_unary()
            if val is None:
                return None
            if op == "+":
                return val
            if op == "-":
                return (-val[1], -val[0])
            ve = exact(val)
            return None if ve is None else ((~ve, ~ve) if op == "~" else (int(ve == 0), int(ve == 0)))
        return parse_primary()

    def parse_primary() -> IntBounds | None:
        nonlocal idx
        t = peek()
        if t is None:
            return None
        if t.kind == "NUM":
            consume()
            raw_num = t.text.replace("'", "").rstrip("uUlL")
            try:
                v = int(raw_num, 8) if (len(raw_num) > 1 and raw_num[0] == "0" and raw_num[1].isdigit()) else int(raw_num, 0)
            except ValueError:
                return None
            return (v, v)
        if t.kind == "ID":
            if t.text == "sizeof" and idx + 1 < n and tokens[idx + 1].kind == "OP" and tokens[idx + 1].text == "(":
                end_p = _find_matching(tokens, idx + 1, "(", ")")
                inner = tokens[idx + 2 : end_p]
                idx = end_p + 1
                head = _parse_type_head(inner, 0)
                if head is not None:
                    _, _, tname, nxt = head
                    rest_sz = inner[nxt:]
                    arr_mult: IntBounds = (1, 1)
                    k_sz = 0
                    has_ptr = False
                    while k_sz < len(rest_sz):
                        if rest_sz[k_sz].kind == "OP" and rest_sz[k_sz].text == "*":
                            has_ptr = True
                            k_sz += 1
                        elif rest_sz[k_sz].kind == "OP" and rest_sz[k_sz].text == "[":
                            end_b = _find_matching(rest_sz, k_sz, "[", "]")
                            dim_b = eval_int_bounds_tokens(rest_sz[k_sz + 1 : end_b], env, aliases)
                            if dim_b is None or dim_b[0] < 0:
                                return None
                            arr_mult = (arr_mult[0] * dim_b[0], arr_mult[1] * dim_b[1])
                            k_sz = end_b + 1
                        else:
                            k_sz += 1
                    if has_ptr:
                        return (8 * arr_mult[0], 8 * arr_mult[1])
                    if tname in aliases:
                        tname, _, a_ptr = aliases[tname]
                        if a_ptr > 0:
                            return (8 * arr_mult[0], 8 * arr_mult[1])
                    sz = _SIZEOF_TYPES.get(tname)
                    if sz is not None:
                        return (sz * arr_mult[0], sz * arr_mult[1])
                return None
            if t.text == "static_cast" and idx + 1 < n and tokens[idx + 1].kind == "OP" and tokens[idx + 1].text == "<":
                end_a = _find_matching_angle(tokens, idx + 1)
                if end_a != -1 and end_a + 1 < n and tokens[end_a + 1].kind == "OP" and tokens[end_a + 1].text == "(":
                    idx = end_a + 2
                    inner = parse_ternary()
                    if not is_op(")"):
                        return None
                    consume()
                    return inner
                return None
            consume()
            parts = [t.text]
            while is_op("::") and idx + 1 < n and tokens[idx + 1].kind == "ID":
                consume()
                parts.extend(("::", consume().text))
            qname = "".join(parts)
            if qname == "true":
                return (1, 1)
            if qname == "false":
                return (0, 0)
            return env.get(qname)
        if is_op("("):
            close_p = _find_matching(tokens, idx, "(", ")")
            if close_p > idx + 1 and close_p + 1 < n:
                cast_toks = tokens[idx + 1 : close_p]
                nxt_tok = tokens[close_p + 1]
                if (
                    all(ct.kind == "ID" or (ct.kind == "OP" and ct.text == "::") for ct in cast_toks)
                    and not any(ct.text in env for ct in cast_toks if ct.kind == "ID")
                    and (nxt_tok.kind in ("ID", "NUM") or (nxt_tok.kind == "OP" and nxt_tok.text in ("(", "+", "-", "~", "!")))
                ):
                    _ct_quals = {"const", "volatile", "unsigned", "signed", "long", "short"}
                    _known_t = _INT_BASE_TYPES | set(_SIZEOF_TYPES) | set(aliases)
                    _ct_names = [ct.text for ct in cast_toks if ct.kind == "ID" and ct.text not in _ct_quals]
                    _ct_qname = "::".join(_ct_names) if _ct_names else ""
                    _is_known_type = (
                        (not _ct_names and any(ct.text in {"unsigned", "signed", "long", "short"} for ct in cast_toks))
                        or (_ct_qname in _known_t)
                        or (len(_ct_names) == 1 and _ct_names[0] in _known_t)
                    )
                    if _is_known_type:
                        idx = close_p + 1
                        return parse_unary()
            consume()
            inner = parse_ternary()
            if not is_op(")"):
                return None
            consume()
            return inner
        return None

    res = parse_ternary()
    return res if idx == n else None


def tokens_to_compact_str(toks: list[Tok]) -> str:
    """Format a token list back into clean readable C++ text (for error buffer labels)."""
    if not toks:
        return ""
    out: list[str] = []
    no_space_before = {")", "]", ",", ";", "::", ".", "->"}
    no_space_after = {"(", "[", "::", ".", "->"}
    for i, t in enumerate(toks):
        if i > 0:
            prev = toks[i - 1]
            if (
                t.text not in no_space_before
                and prev.text not in no_space_after
                and not (t.text == "(" and prev.kind == "ID")
            ):
                out.append(" ")
        out.append(t.text)
    return "".join(out)

"""Self-contained renderer and exact CPU FP64 references for `templates/cuda/skel_encode_lattice_bmf.cuh`."""
from __future__ import annotations

import math

from .codegen_core import resolve_template_dir

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_encode_lattice_bmf.cuh"

_MODE_TO_KERNEL: dict[str, str] = {
    "e8": "k_quant_encode_e8",
    "leech24": "k_quant_encode_leech24",
    "admm_bmf": "k_quant_encode_admm_bmf",
}

E8_BASIS: list[list[float]] = [
    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
]

P12_ROWS: list[int] = [
    0x7FF,
    0xEE2,
    0xDC5,
    0xB8B,
    0xF16,
    0xE2D,
    0xC5B,
    0x8B7,
    0x96E,
    0xADC,
    0xDB8,
    0xB71,
]

G24_ROWS: list[int] = [((1 << (11 - i)) << 12) | P12_ROWS[i] for i in range(12)]
# Self-dual parity-check matrix H24 = [P12 | I12].
H24_ROWS: list[int] = [(P12_ROWS[i] << 12) | (1 << (11 - i)) for i in range(12)]

_GOLAY_CODEWORDS: list[int] = []
for _m in range(4096):
    _c = 0
    for _i in range(12):
        if (_m >> (11 - _i)) & 1:
            _c ^= G24_ROWS[_i]
    _GOLAY_CODEWORDS.append(_c)


def render_encode_lattice_bmf_cu(*, mode: str = "all", block_threads: int = 128) -> str:
    """Render a self-contained `.cu` inlining `skel_encode_lattice_bmf.cuh` (safe for Docker faial & hygiene)."""
    if block_threads not in (32, 64, 128, 256):
        raise ValueError(f"Unsupported block_threads={block_threads}")
    if mode != "all" and mode not in _MODE_TO_KERNEL:
        raise ValueError(f"Unsupported mode={mode!r}")
    src = TEMPLATE_PATH.read_text(encoding="utf-8")
    body = "\n".join(line for line in src.splitlines() if line.strip() != "#pragma once")
    insts: list[str] = []
    if mode in ("all", "e8"):
        insts.append(
            f"template __global__ void gpu_triage_cg::k_quant_encode_e8<{block_threads}>("
            "const float*, uint32_t*, float*, int, int, float, float);",
        )
    if mode in ("all", "leech24"):
        insts.append(
            f"template __global__ void gpu_triage_cg::k_quant_encode_leech24<{block_threads}>("
            "const float*, uint64_t*, float*, int, float, float);",
        )
    if mode in ("all", "admm_bmf"):
        insts.append(
            f"template __global__ void gpu_triage_cg::k_quant_encode_admm_bmf<{block_threads}>("
            "const float*, float*, float*, float*, float*, uint32_t*, uint32_t*, float*, float*, "
            "int, int, int, int, int, int, float);",
        )
    return body + "\n\n" + "\n".join(insts) + "\n"


def _rint_even(x: float) -> float:
    return float(round(x))


def _d8_nearest_fp64(x: list[float]) -> list[float]:
    r = [_rint_even(v) for v in x]
    s = round(sum(r))
    if (s & 1) != 0:
        best_i = 0
        best_d = abs(x[0] - r[0])
        for i in range(1, 8):
            d = abs(x[i] - r[i])
            if d > best_d:
                best_d = d
                best_i = i
        r[best_i] += 1.0 if x[best_i] >= r[best_i] else -1.0
    return r


def e8_nearest_fp64(x: list[float], *, use_half_coset: bool = True) -> list[float]:
    g0 = _d8_nearest_fp64(x)
    if not use_half_coset:
        return g0
    g1 = [v + 0.5 for v in _d8_nearest_fp64([v - 0.5 for v in x])]
    d0 = sum((x[i] - g0[i]) ** 2 for i in range(8))
    d1 = sum((x[i] - g1[i]) ** 2 for i in range(8))
    return g1 if d1 < d0 else g0


def verify_e8_member(z: list[float], tol: float = 1e-6) -> tuple[bool, str]:
    if len(z) != 8:
        return False, f"expected length 8, got {len(z)}"
    u = [round(2.0 * v) for v in z]
    if any(abs(2.0 * z[i] - u[i]) > tol for i in range(8)):
        return False, "coordinates not half-integers"
    p = u[0] & 1
    if any((v & 1) != p for v in u):
        return False, "mixed integer/half-integer parity"
    if (sum(u) & 3) != 0:
        return False, f"sum(2*z) mod 4 = {sum(u) & 3} != 0"
    return True, "ok"


def e8_fwd_k_fp64(z: list[float], bits: int) -> list[int]:
    q = 8 if bits == 3 else 4
    u = [round(2.0 * v) for v in z]
    k: list[int] = []
    for m in range(8):
        if m == 0:
            dot4 = sum(u[0:7]) - 7 * u[7]
        elif m < 7:
            dot4 = 2 * sum(u[m:7]) - 2 * (7 - m) * u[7]
        else:
            dot4 = 4 * u[7]
        k.append((dot4 >> 2) & (q - 1))
    return k


def e8_pack_index(k: list[int], bits: int) -> int:
    val = 0
    for i in range(8):
        val |= (k[i] & ((1 << bits) - 1)) << (i * bits)
    return val


def e8_unpack_index(packed: int, bits: int) -> list[int]:
    mask = (1 << bits) - 1
    return [(packed >> (i * bits)) & mask for i in range(8)]


def e8_decode_k_fp64(k: list[int], bits: int, *, use_half_coset: bool = True) -> list[float]:
    q = 8 if bits == 3 else 4
    bk = [0.5 * k[7] for _ in range(8)]
    bk[0] += float(2 * k[0] - k[1])
    for i in range(1, 6):
        bk[i] += float(k[i] - k[i + 1])
    bk[6] += float(k[6])
    g = e8_nearest_fp64([v / float(q) for v in bk], use_half_coset=use_half_coset)
    return [bk[i] - float(q) * g[i] for i in range(8)]


def _e8_roundtrip_ok_fp64(z: list[float], bits: int) -> bool:
    k = e8_fwd_k_fp64(z, bits)
    zr = e8_decode_k_fp64(k, bits)
    return all(abs(zr[i] - z[i]) <= 1e-6 for i in range(8))


def e8_encode_fp64(
    x: list[float],
    bits: int,
    scale: float,
    *,
    use_half_coset: bool = True,
) -> tuple[int, list[float]]:
    y = [v / scale for v in x]
    z_raw = e8_nearest_fp64(y, use_half_coset=use_half_coset)
    z = z_raw
    if not _e8_roundtrip_ok_fp64(z_raw, bits):
        lo, hi = 0.05, 1.0
        bz = [0.0] * 8
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            zm = e8_nearest_fp64([v * mid for v in y], use_half_coset=use_half_coset)
            if _e8_roundtrip_ok_fp64(zm, bits):
                lo = mid
                bz = zm
            else:
                hi = mid
        z = bz
        if bits == 2:
            best_z = bz
            best_d = sum((y[i] - bz[i]) ** 2 for i in range(8))
            sp = [0.5 if z_raw[i] >= 0.0 else -0.5 for i in range(8)]
            if sum(1 for v in sp if v < 0.0) & 1:
                mi = min(range(8), key=lambda i: (abs(z_raw[i]), i))
                sp[mi] = -sp[mi]
            cand = [z_raw[i] - sp[i] for i in range(8)]
            if _e8_roundtrip_ok_fp64(cand, bits):
                dc = sum((y[i] - cand[i]) ** 2 for i in range(8))
                if dc < best_d:
                    best_d = dc
                    best_z = cand
            ord_i = sorted(range(8), key=lambda i: (-abs(z_raw[i]), i))
            for a, b in ((ord_i[0], ord_i[1]), (ord_i[0], ord_i[2]), (ord_i[1], ord_i[2])):
                cand2 = list(z_raw)
                cand2[a] -= 1.0 if z_raw[a] >= 0.0 else -1.0
                cand2[b] -= 1.0 if z_raw[b] >= 0.0 else -1.0
                if _e8_roundtrip_ok_fp64(cand2, bits):
                    dc = sum((y[i] - cand2[i]) ** 2 for i in range(8))
                    if dc < best_d:
                        best_d = dc
                        best_z = cand2
            z = best_z
    k = e8_fwd_k_fp64(z, bits)
    packed = e8_pack_index(k, bits)
    decoded = [v * scale for v in e8_decode_k_fp64(k, bits, use_half_coset=use_half_coset)]
    return packed, decoded


def verify_golay_codeword(c: int) -> bool:
    return all(not (h_row & c).bit_count() & 1 for h_row in H24_ROWS)


def verify_leech24_member(u: list[int]) -> tuple[bool, str]:
    if len(u) != 24:
        return False, f"expected length 24, got {len(u)}"
    p = u[0] & 1
    if any((v & 1) != p for v in u):
        return False, "mixed integer parity across 24 coordinates"
    if (sum(u) & 7) != 4 * p:
        return False, f"sum(u) mod 8 = {sum(u) & 7} != {4 * p}"
    c = 0
    for i in range(24):
        bit = ((u[i] - p) >> 1) & 1
        c |= bit << (23 - i)
    if not verify_golay_codeword(c):
        return False, "Golay H24 syndrome nonzero"
    return True, "ok"


def leech24_nearest_fp64(y: list[float]) -> list[int]:
    best_d = float("inf")
    best_u = [0] * 24
    for p in (0, 1):
        v0 = [round((y[i] - p) * 0.25) * 4 + p for i in range(24)]
        v1 = [round((y[i] - p - 2) * 0.25) * 4 + p + 2 for i in range(24)]
        d0 = [(y[i] - v0[i]) ** 2 for i in range(24)]
        d1 = [(y[i] - v1[i]) ** 2 for i in range(24)]
        delta = [d1[i] - d0[i] for i in range(24)]
        du = [v1[i] - v0[i] for i in range(24)]
        s0 = [4 if y[i] >= v0[i] else -4 for i in range(24)]
        s1 = [4 if y[i] >= v1[i] else -4 for i in range(24)]
        fc0 = [(y[i] - (v0[i] + s0[i])) ** 2 - d0[i] for i in range(24)]
        fc1 = [(y[i] - (v1[i] + s1[i])) ** 2 - d1[i] for i in range(24)]
        base_d = sum(d0)
        base_s = sum(v0)
        target = 4 * p
        local_d = float("inf")
        local_c = 0
        for c in _GOLAY_CODEWORDS:
            tot_d = base_d
            tot_s = base_s
            min_fc = float("inf")
            for j in range(24):
                if (c >> (23 - j)) & 1:
                    tot_d += delta[j]
                    tot_s += du[j]
                    fcj = fc1[j]
                else:
                    fcj = fc0[j]
                min_fc = min(min_fc, fcj)
            if (tot_s & 7) != target:
                tot_d += min_fc
            if tot_d < local_d:
                local_d = tot_d
                local_c = c
        if local_d < best_d:
            best_d = local_d
            u = [v1[i] if ((local_c >> (23 - i)) & 1) else v0[i] for i in range(24)]
            if (sum(u) & 7) != target:
                best_fi = min(
                    range(24),
                    key=lambda i: (fc1[i] if ((local_c >> (23 - i)) & 1) else fc0[i], i),
                )
                u[best_fi] += s1[best_fi] if ((local_c >> (23 - best_fi)) & 1) else s0[best_fi]
            best_u = u
    return best_u


def leech24_fwd_pack48(u: list[int]) -> int:
    w = list(u)
    k = [0] * 24
    k0 = w[0]
    k[0] = k0
    for j in range(23):
        w[j] -= k0
    w[23] -= 5 * k0
    for i in range(1, 12):
        ki = w[i] >> 1
        k[i] = ki
        w[i] -= 2 * ki
        pm = P12_ROWS[i]
        for j in range(12):
            if (pm >> (11 - j)) & 1:
                w[12 + j] -= 2 * ki
    for i in range(12, 23):
        ki = w[i] >> 2
        k[i] = ki
        w[i] -= 4 * ki
        w[23] -= 4 * ki
    k[23] = w[23] >> 3
    code = 0
    for i in range(24):
        code |= (k[i] & 3) << (2 * i)
    return code


def leech24_decode48(code: int) -> list[int]:
    k = [(code >> (2 * i)) & 3 for i in range(24)]
    bk = [k[0]] * 23 + [5 * k[0]]
    for i in range(1, 12):
        ki = k[i]
        bk[i] += 2 * ki
        pm = P12_ROWS[i]
        for j in range(12):
            if (pm >> (11 - j)) & 1:
                bk[12 + j] += 2 * ki
    for i in range(12, 23):
        bk[i] += 4 * k[i]
        bk[23] += 4 * k[i]
    bk[23] += 8 * k[23]
    g = leech24_nearest_fp64([v * 0.25 for v in bk])
    return [bk[i] - 4 * g[i] for i in range(24)]


def _leech24_roundtrip_ok(u: list[int]) -> bool:
    if any(v != 0 for v in leech24_nearest_fp64([t * 0.25 for t in u])):
        return False
    code = leech24_fwd_pack48(u)
    return leech24_decode48(code) == u


def leech24_encode_fp64(x: list[float], scale: float) -> tuple[int, list[int], list[float]]:
    y = [v / scale for v in x]
    u = leech24_nearest_fp64(y)
    if not _leech24_roundtrip_ok(u):
        lo, hi = 0.05, 1.0
        bu = [0] * 24
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            um = leech24_nearest_fp64([v * mid for v in y])
            if _leech24_roundtrip_ok(um):
                lo = mid
                bu = um
            else:
                hi = mid
        u = bu
    code = leech24_fwd_pack48(u)
    return code, u, [float(v) * scale for v in u]


def pack_bitplanes_u32(signs: list[float]) -> list[int]:
    n_words = (len(signs) + 31) >> 5
    out = [0] * n_words
    for i, val in enumerate(signs):
        if val >= 0.0:
            out[i >> 5] |= 1 << (i & 31)
    return out


def unpack_bitplanes_u32(words: list[int], count: int) -> list[float]:
    return [1.0 if ((words[i >> 5] >> (i & 31)) & 1) else -1.0 for i in range(count)]


def _invert_small_sym_fp64(mat: list[list[float]]) -> list[list[float]]:
    r = len(mat)
    a = [list(row) for row in mat]
    inv = [[1.0 if i == j else 0.0 for j in range(r)] for i in range(r)]
    for p in range(r):
        diag = a[p][p]
        inv_d = (1.0 / diag) if abs(diag) > 1e-12 else 1.0
        for j in range(r):
            a[p][j] *= inv_d
            inv[p][j] *= inv_d
        for i in range(r):
            if i == p:
                continue
            f = a[i][p]
            for j in range(r):
                a[i][j] -= f * a[p][j]
                inv[i][j] -= f * inv[p][j]
    return inv


def admm_bmf_tile_fp64(
    w_tile: list[list[float]],
    u_init: list[list[float]],
    v_init: list[list[float]],
    *,
    n_iters: int = 20,
    rho: float = 0.5,
) -> tuple[float, list[list[float]], list[list[float]], list[float]]:
    rows = len(w_tile)
    k_cols = len(w_tile[0])
    rank = len(u_init[0])
    u = [list(r) for r in u_init]
    v = [list(r) for r in v_init]
    lu = [[0.0] * rank for _ in range(rows)]
    lv = [[0.0] * k_cols for _ in range(rank)]
    w_norm2 = sum(w_tile[n][k] ** 2 for n in range(rows) for k in range(k_cols))
    inv_w_norm = (1.0 / math.sqrt(w_norm2)) if w_norm2 > 1e-18 else 0.0
    best_res = float("inf")
    best_alpha = 1.0
    res_hist: list[float] = []

    def _opt_alpha() -> tuple[float, float]:
        num = 0.0
        den = 0.0
        for n in range(rows):
            for k in range(k_cols):
                uv = sum(u[n][t] * v[t][k] for t in range(rank))
                num += w_tile[n][k] * uv
                den += uv * uv
        alpha = (num / den) if den > 1e-12 else 1.0
        err2 = 0.0
        for n in range(rows):
            for k in range(k_cols):
                uv = sum(u[n][t] * v[t][k] for t in range(rank))
                d = w_tile[n][k] - alpha * uv
                err2 += d * d
        return alpha, math.sqrt(err2) * inv_w_norm

    for _ in range(n_iters):
        alpha, _ = _opt_alpha()
        a_v = [
            [(alpha * alpha) * sum(v[i][k] * v[j][k] for k in range(k_cols)) + (rho if i == j else 0.0) for j in range(rank)]
            for i in range(rank)
        ]
        inv_av = _invert_small_sym_fp64(a_v)
        for n in range(rows):
            rhs = [alpha * sum(w_tile[n][k] * v[t][k] for k in range(k_cols)) + rho * (u[n][t] - lu[n][t]) for t in range(rank)]
            for t in range(rank):
                uc = sum(rhs[s] * inv_av[s][t] for s in range(rank))
                z_new = 1.0 if (uc + lu[n][t] >= 0.0) else -1.0
                lu[n][t] += uc - z_new
                u[n][t] = z_new
        a_u = [
            [(alpha * alpha) * sum(u[n][i] * u[n][j] for n in range(rows)) + (rho if i == j else 0.0) for j in range(rank)]
            for i in range(rank)
        ]
        inv_au = _invert_small_sym_fp64(a_u)
        for k in range(k_cols):
            rhs = [alpha * sum(u[n][t] * w_tile[n][k] for n in range(rows)) + rho * (v[t][k] - lv[t][k]) for t in range(rank)]
            for t in range(rank):
                vc = sum(inv_au[t][s] * rhs[s] for s in range(rank))
                z_new = 1.0 if (vc + lv[t][k] >= 0.0) else -1.0
                lv[t][k] += vc - z_new
                v[t][k] = z_new
        alpha_cur, rel_err = _opt_alpha()
        if rel_err < best_res:
            best_res = rel_err
            best_alpha = alpha_cur
        res_hist.append(best_res)
    return best_alpha, u, v, res_hist


def sqnr_db(ref: list[float], est: list[float]) -> float:
    sig = sum(v * v for v in ref)
    err = sum((ref[i] - est[i]) ** 2 for i in range(len(ref)))
    if err <= 0.0:
        return 100.0
    return 10.0 * math.log10(sig / err)

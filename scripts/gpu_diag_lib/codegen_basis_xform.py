"""Self-contained renderer and exact CPU FP64 references for `templates/cuda/skel_basis_transform.cuh`."""
from __future__ import annotations

import math

from .codegen_core import resolve_template_dir

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_basis_transform.cuh"

_MODE_TO_KERNEL: dict[str, str] = {
    "fwht128": "k_quant_basis_fwht128",
    "kron_fwht": "k_quant_basis_kron_fwht",
    "rhad256": "k_quant_basis_rhad256",
    "flatquant_kron": "k_quant_basis_flatquant_kron",
}


def render_basis_xform_cu(*, mode: str = "all", block_threads: int = 128) -> str:
    """Render a self-contained `.cu` inlining `skel_basis_transform.cuh` (safe for Docker faial & hygiene)."""
    if block_threads not in (32, 64, 128, 256):
        raise ValueError(f"Unsupported block_threads={block_threads}")
    if mode != "all" and mode not in _MODE_TO_KERNEL:
        raise ValueError(f"Unsupported mode={mode!r}")
    src = TEMPLATE_PATH.read_text(encoding="utf-8")
    body = "\n".join(line for line in src.splitlines() if line.strip() != "#pragma once")
    insts: list[str] = []
    if mode in ("all", "fwht128"):
        insts.append(
            f"template __global__ void gpu_triage_cg::k_quant_basis_fwht128<{block_threads}>("
            "const float*, const float*, float*, int, int, int, int);",
        )
    if mode in ("all", "kron_fwht"):
        insts.append(
            f"template __global__ void gpu_triage_cg::k_quant_basis_kron_fwht<{block_threads}>("
            "const float*, const float*, float*, int, int, int, int, int);",
        )
    if mode in ("all", "rhad256"):
        insts.append(
            f"template __global__ void gpu_triage_cg::k_quant_basis_rhad256<{block_threads}>("
            "const float*, float*, uint64_t, int, int, int, int);",
        )
    if mode in ("all", "flatquant_kron"):
        insts.append(
            f"template __global__ void gpu_triage_cg::k_quant_basis_flatquant_kron<{block_threads}>("
            "const float*, const float*, const float*, float*, int, int, int, int, int);",
        )
    return body + "\n\n" + "\n".join(insts) + "\n"


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def rademacher_sign_fp64(seed: int, idx: int) -> float:
    h = _splitmix64((seed ^ ((idx * 0xD6E8FEB86659FD93) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF)
    return -1.0 if (h & 1) else 1.0


def _fwht_inplace_fp64(vec: list[float]) -> list[float]:
    n = len(vec)
    out = [float(v) for v in vec]
    step = 1
    while step < n:
        for base in range(0, n, step * 2):
            for j in range(step):
                a = out[base + j]
                b = out[base + j + step]
                out[base + j] = a + b
                out[base + j + step] = a - b
        step *= 2
    inv_sqrt = 1.0 / math.sqrt(float(n))
    return [v * inv_sqrt for v in out]


def fwht128_fp64(
    rows: list[list[float]],
    *,
    signs: list[float] | None = None,
    is_inverse: bool = False,
) -> list[list[float]]:
    out: list[list[float]] = []
    for row in rows:
        k = len(row)
        if k % 128 != 0:
            raise ValueError(f"k_cols={k} must be a multiple of 128")
        res = [0.0] * k
        for ch in range(0, k, 128):
            blk = [float(row[ch + i]) for i in range(128)]
            if signs is not None and not is_inverse:
                blk = [blk[i] * float(signs[ch + i]) for i in range(128)]
            blk = _fwht_inplace_fp64(blk)
            if signs is not None and is_inverse:
                blk = [blk[i] * float(signs[ch + i]) for i in range(128)]
            for i in range(128):
                res[ch + i] = blk[i]
        out.append(res)
    return out


def kron_fwht_fp64(
    rows: list[list[float]],
    kron_m: int,
    *,
    q_mat: list[list[float]] | None = None,
    is_inverse: bool = False,
) -> list[list[float]]:
    if kron_m <= 0:
        raise ValueError("kron_m must be positive")
    out: list[list[float]] = []
    for row in rows:
        if len(row) != kron_m * 128:
            raise ValueError(f"row width {len(row)} != {kron_m * 128}")
        blocks = [_fwht_inplace_fp64([float(row[c * 128 + i]) for i in range(128)]) for c in range(kron_m)]
        res = [0.0] * (kron_m * 128)
        for r_out in range(kron_m):
            for c_in in range(kron_m):
                if q_mat is None:
                    qv = 1.0 if r_out == c_in else 0.0
                else:
                    qv = float(q_mat[c_in][r_out] if is_inverse else q_mat[r_out][c_in])
                if qv == 0.0:
                    continue
                base = r_out * 128
                blk = blocks[c_in]
                for i in range(128):
                    res[base + i] += qv * blk[i]
        out.append(res)
    return out


def rhad256_fp64(
    rows: list[list[float]],
    *,
    rad_seed: int = 0x51A7F00D,
    is_inverse: bool = False,
) -> list[list[float]]:
    out: list[list[float]] = []
    for row in rows:
        k = len(row)
        if k % 256 != 0:
            raise ValueError(f"k_cols={k} must be a multiple of 256")
        res = [0.0] * k
        for ch in range(0, k, 256):
            sgns = [rademacher_sign_fp64(rad_seed, ch + i) for i in range(256)]
            blk = [float(row[ch + i]) * (1.0 if is_inverse else sgns[i]) for i in range(256)]
            blk = _fwht_inplace_fp64(blk)
            if is_inverse:
                blk = [blk[i] * sgns[i] for i in range(256)]
            for i in range(256):
                res[ch + i] = blk[i]
        out.append(res)
    return out


def flatquant_kron_fp64(
    rows: list[list[float]],
    p_l: list[list[float]],
    p_r: list[list[float]],
) -> list[list[float]]:
    """Compute `vec(P_L @ X @ P_R^T)` in FP64 for each flattened `[p_l_dim, p_r_dim]` row."""
    pl_d = len(p_l)
    pr_d = len(p_r)
    out: list[list[float]] = []
    for row in rows:
        if len(row) != pl_d * pr_d:
            raise ValueError(f"row width {len(row)} != {pl_d * pr_d}")
        res = [0.0] * (pl_d * pr_d)
        for l_idx in range(pl_d):
            for r_idx in range(pr_d):
                acc = 0.0
                for i in range(pl_d):
                    pl_li = float(p_l[l_idx][i])
                    inner = 0.0
                    for j in range(pr_d):
                        inner += float(row[i * pr_d + j]) * float(p_r[r_idx][j])
                    acc += pl_li * inner
                res[l_idx * pr_d + r_idx] = acc
        out.append(res)
    return out


def invert_matrix_fp64(mat: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan FP64 inverse with partial pivoting (for FlatQuant test verification)."""
    n = len(mat)
    aug = [
        [float(mat[r][c]) for c in range(n)] + [1.0 if r == c else 0.0 for c in range(n)]
        for r in range(n)
    ]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1.0e-12:
            raise ValueError("matrix is singular")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = 1.0 / aug[col][col]
        aug[col] = [v * inv_p for v in aug[col]]
        for r in range(n):
            if r == col:
                continue
            f = aug[r][col]
            if f != 0.0:
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def excess_kurtosis_fp64(rows: list[list[float]]) -> float:
    vals = [float(x) for row in rows for x in row]
    n = len(vals)
    if n == 0:
        return 0.0
    mean = sum(vals) / float(n)
    var = sum((x - mean) ** 2 for x in vals) / float(n)
    if var <= 1.0e-30:
        return 0.0
    mu4 = sum((x - mean) ** 4 for x in vals) / float(n)
    return (mu4 / (var * var)) - 3.0

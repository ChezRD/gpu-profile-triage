"""Host FP64 reference and self-contained CUDA renderer for `skel_svd_keeper.cuh`."""
from __future__ import annotations

import math

from .codegen_core import resolve_template_dir

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_svd_keeper.cuh"


def render_svd_keeper_cu(*, mode: str = "all", block_threads: int = 128) -> str:
    """Render a self-contained `.cu` wrapper inlining `templates/cuda/skel_svd_keeper.cuh`."""
    if block_threads not in (32, 64, 128, 256):
        raise ValueError(f"Unsupported block_threads={block_threads}")
    hdr_src = "\n".join(
        ln for ln in TEMPLATE_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip() != "#pragma once"
    )
    kernels: dict[str, str] = {
        "sketch_y": (
            f'extern "C" __global__ __launch_bounds__({block_threads}) void k_svd_sketch_y_slab(\n'
            "    const float* __restrict__ w_slab, const float* __restrict__ omega, double* __restrict__ y_slab,\n"
            "    int slab_rows, int k_cols, int q_dim\n"
            ") {\n"
            f"    gpu_triage_cg::svd_sketch_y_slab_impl<{block_threads}>(w_slab, omega, y_slab, slab_rows, k_cols, q_dim);\n"
            "}\n"
        ),
        "sketch_g": (
            f'extern "C" __global__ __launch_bounds__({block_threads}) void k_svd_sketch_g_slab(\n'
            "    const float* __restrict__ w_slab, const double* __restrict__ y_slab, double* __restrict__ g_accum,\n"
            "    int slab_rows, int k_cols, int q_dim\n"
            ") {\n"
            f"    gpu_triage_cg::svd_sketch_g_slab_impl<{block_threads}>(w_slab, y_slab, g_accum, slab_rows, k_cols, q_dim);\n"
            "}\n"
        ),
        "finalize_v": (
            'extern "C" __global__ __launch_bounds__(64, 16) void k_svd_finalize_v(\n'
            "    const double* __restrict__ g_accum, double* __restrict__ q_buf, double* __restrict__ r_buf,\n"
            "    double* __restrict__ sym_buf, double* __restrict__ evec_buf, double* __restrict__ v_out,\n"
            "    int k_cols, int q_dim, int rank\n"
            ") {\n"
            "    gpu_triage_cg::svd_finalize_v_impl(g_accum, q_buf, r_buf, sym_buf, evec_buf, v_out, k_cols, q_dim, rank);\n"
            "}\n"
        ),
        "compute_u": (
            f'extern "C" __global__ __launch_bounds__({block_threads}) void k_svd_compute_u_slab(\n'
            "    const float* __restrict__ w_slab, const double* __restrict__ v_mat, double* __restrict__ u_slab,\n"
            "    int slab_rows, int k_cols, int rank\n"
            ") {\n"
            f"    gpu_triage_cg::svd_compute_u_slab_impl<{block_threads}>(w_slab, v_mat, u_slab, slab_rows, k_cols, rank);\n"
            "}\n"
        ),
        "subtract_res": (
            f'extern "C" __global__ __launch_bounds__({block_threads}) void k_svd_subtract_res_slab(\n'
            "    const float* __restrict__ w_slab, const double* __restrict__ u_slab, const double* __restrict__ v_mat,\n"
            "    float* __restrict__ w_res_slab, int slab_rows, int k_cols, int rank\n"
            ") {\n"
            f"    gpu_triage_cg::svd_subtract_res_slab_impl<{block_threads}>(w_slab, u_slab, v_mat, w_res_slab, slab_rows, k_cols, rank);\n"
            "}\n"
        ),
        "keeper_saliency": (
            f'extern "C" __global__ __launch_bounds__({block_threads}) void k_keeper_saliency_slab(\n'
            "    const float* __restrict__ w_slab, double* __restrict__ col_norm2, int slab_rows, int k_cols\n"
            ") {\n"
            f"    gpu_triage_cg::keeper_saliency_slab_impl<{block_threads}>(w_slab, col_norm2, slab_rows, k_cols);\n"
            "}\n"
        ),
        "keeper_select": (
            'extern "C" __global__ __launch_bounds__(32, 24) void k_keeper_select_topk(\n'
            "    const double* __restrict__ col_norm2, const float* __restrict__ diag_inv,\n"
            "    double* __restrict__ out_scores, uint8_t* __restrict__ out_selected_mask,\n"
            "    int32_t* __restrict__ out_keeper_idx, int k_cols, int keeper_cols\n"
            ") {\n"
            "    gpu_triage_cg::keeper_select_topk_impl(col_norm2, diag_inv, out_scores, out_selected_mask, out_keeper_idx, k_cols, keeper_cols);\n"
            "}\n"
        ),
        "keeper_extract": (
            f'extern "C" __global__ __launch_bounds__({block_threads}) void k_keeper_extract_slab(\n'
            "    const float* __restrict__ w_slab, const int32_t* __restrict__ keeper_idx,\n"
            "    const uint8_t* __restrict__ selected_mask, float* __restrict__ keeper_w_slab,\n"
            "    float* __restrict__ w_res_slab, int slab_rows, int k_cols, int keeper_cols, int zero_in_res\n"
            ") {\n"
            f"    gpu_triage_cg::keeper_extract_slab_impl<{block_threads}>("
            "w_slab, keeper_idx, selected_mask, keeper_w_slab, w_res_slab, slab_rows, k_cols, keeper_cols, zero_in_res);\n"
            "}\n"
        ),
    }
    if mode == "all":
        body = "\n".join(kernels.values())
    elif mode in kernels:
        body = kernels[mode]
    else:
        raise ValueError(f"Unsupported mode={mode!r} (expected 'all' or one of {sorted(kernels.keys())})")
    return f"{hdr_src}\n\n{body}"


def compute_keeper_reference_fp64(
    w_rows: list[list[float]],
    diag_inv: list[float],
    keeper_cols: int,
) -> tuple[list[float], list[int]]:
    """Exact CPU FP64 reference for `S_j = sum_i W[i,j]^2 / max([H^-1]_jj, 1e-12)` and sorted top-K `keeper_idx`."""
    k_cols = len(diag_inv)
    col_norm2 = [0.0] * k_cols
    for row in w_rows:
        for j in range(k_cols):
            val = float(row[j])
            col_norm2[j] += val * val
    scores = [col_norm2[j] / max(float(diag_inv[j]), 1e-12) for j in range(k_cols)]
    ranked = sorted(range(k_cols), key=lambda j: (-scores[j], j))
    top_k = sorted(ranked[: min(keeper_cols, k_cols)])
    return scores, top_k


def compute_sketch_g_fp64(
    w_rows: list[list[float]],
    omega: list[list[float]],
) -> list[list[float]]:
    """Exact CPU FP64 reference for `G = W^T * (W * Omega)`."""
    n_rows = len(w_rows)
    k_cols = len(omega)
    q_dim = len(omega[0]) if omega else 0
    y_mat = [[0.0] * q_dim for _ in range(n_rows)]
    for r in range(n_rows):
        wr = w_rows[r]
        for c in range(q_dim):
            y_mat[r][c] = math.fsum(float(wr[k]) * float(omega[k][c]) for k in range(k_cols))
    g_mat = [[0.0] * q_dim for _ in range(k_cols)]
    for k in range(k_cols):
        for c in range(q_dim):
            g_mat[k][c] = math.fsum(float(w_rows[r][k]) * y_mat[r][c] for r in range(n_rows))
    return g_mat

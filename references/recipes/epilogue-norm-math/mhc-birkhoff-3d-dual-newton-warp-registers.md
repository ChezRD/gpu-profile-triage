# `mhc-birkhoff-3d-dual-newton-warp-registers`

- **Op:** `residual.hyper_connection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Solving `4x4` Manifold-Constrained Hyper-Connection (mHC) Birkhoff projection via an unconstrained 3D dual Newton solver (and implicit differentiation backward) packed 2 matrices per warp strictly in registers (`35` regs, `0 B` SMEM, `0 B` stack) converges to `<= 1.56e-6` marginal error in `3–5` iterations where 20-step Sinkhorn fails (`7.04e-2` error, `smax > 1`).

## Mechanism & Math
Manifold-Constrained Hyper-Connections (mHC) project a `4x4` residual mixing matrix $\exp(R)$ onto the Birkhoff polytope $\mathcal{B}_4$ (doubly stochastic matrices, $\sigma_{\max}(T) \le 1$) to preserve identity signal conservation across deep layers. Standard 20-step Sinkhorn-Knopp fails to converge on moderate-to-large entries ($\sigma = 3..5$), leaving marginal errors of `4%–7%` and $\sigma_{\max} > 1$ (exponentially destabilizing deep residual stacks).

Formulating Birkhoff projection as entropic optimal transport ($\eta = 1, a = b = \mathbf{1}_4$) eliminates the shift redundancy $(\alpha + c\mathbf{1}, \beta - c\mathbf{1})$ by fixing $\beta_4 = 0$, leaving a strictly convex unconstrained 3D problem over $x = (\beta_1, \beta_2, \beta_3)^T$:
- $U_{ij} = R_{ij} + \beta_j$, stabilized row-wise softmax $T_{ij} = \frac{\exp(U_{ij} - \mu_i)}{\sum_k \exp(U_{ik} - \mu_i)}$ ($\mu_i = \max_k U_{ik}$).
- Gradient $g = c - \mathbf{1}_3$ where $c_j = \sum_{i=1}^4 T_{ij}$; closed-form symmetric $3 \times 3$ Hessian $H = \text{diag}(c) - T_{-4}^T T_{-4}$ inverted via exact $3 \times 3$ adjugate/determinant (`rcp.approx.ftz.f32` — **never** `__frcp_rn(det)`, which triggers `44× CALL.REL.NOINC __cuda_sm20_rcp_rn_ftz_f32_slowpath` on `nvcc 13.5`).
- **Register-only 2-matrices-per-warp layout:** Lanes `0..15` own matrix 0 ($4 \times 4$, 1 entry/lane) and lanes `16..31` own matrix 1. Row max/sum uses `__shfl_xor_sync(0xffffffff, val, 1)` and `2`; column sums and Hessian outer products $p_{ab} = \sum_i T_{ia} T_{ib}$ use `__shfl_xor_sync(..., 4)` and `8` (which never cross between lanes `0..15` and `16..31`). Total SMEM = `0 B`; backward pass uses implicit differentiation via the exact final Hessian $\Delta = H(x^*)$ (`0` unrolled state storage).

## Actionable Rule
1. Replace iterative Sinkhorn-Knopp global/SMEM loops for $4 \times 4$ mHC mixing with a warp-register 3D dual Newton kernel (`2` matrices/warp, `0 B` SMEM, `__shfl_xor_sync` masks `1,2` and `4,8`).
2. Add small Tikhonov Hessian damping (`+ 1e-6f` on $H_{11}, H_{22}, H_{33}$) plus Armijo backtracking / bounded fallback (`max_iters <= 12..20`) so extreme logit spreads ($\sigma \ge 10$) never divide by a near-zero determinant. Use inline `rcp.approx.ftz.f32` (zero `CALL` slowpaths on `nvcc 13.5`, `37 regs`, verified `max_err = 2.384e-07` at `sigma=5`, `113,549×` tighter than Sinkhorn-20 `2.707e-02`).
3. For training/autograd, replace unrolled Sinkhorn tape storage with implicit differentiation using $D = \text{diag}(\mu_r - T_{-4} w_{-4}) T^* + T^* \text{diag}(w) - (G \odot T^*)$ where $w_{-4} = H^{-1}(\mu_c - T_{-4}^T \mu_r)$.

## Verification & Falsifier
- Empirical probe: at $\sigma=3.0$ and $5.0$, Sinkhorn-20 max marginal error = `3.98e-2` and `7.04e-2` (`smax = 1.0045, 1.0174`), while Dual-Newton-3D converges in median `4–5` iters to `<= 1.56e-6` (`smax = 1.0000`).
- Empirical probe: `birkhoff_4x4_newton_warp` compiles to `35` registers, `0 B` SMEM, `0 B` stack, `0` barriers.
- **Falsifier:** For expansion rates $n \gg 4$ (e.g., $n = 16$), $(n-1)^3$ dense Hessian inversion outgrows warp registers; restrict closed-form adjugate Newton strictly to $n \le 4$ (`n=4` fits 2/warp, `n=8` requires Cholesky/CG).

## Pitfalls
- Omitting Hessian diagonal damping (`+1e-6f`) and step-size control causes catastrophic divergence on ill-conditioned inputs ($\sigma \ge 10$, empirical testing observed `max_marg_err = 3.00` without fallback).
- Using `0xffffffff` warp shuffles inside an early `break` when one of the two matrices in a warp converges before the other causes Volta+ ITS divergence; keep uniform warp loop or break only when **both** sub-warp matrices satisfy tolerance (`__all_sync`).

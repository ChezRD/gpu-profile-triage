---
id: mlx-row-pruning-shape-fidelity
op: gemm.projection
technique: unused-row-pruning-fidelity-check
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M1-M5) / shape-dispatched GPUs
regime: diffusion conditioning projection pruning M=2 to M=1 across 40 denoising steps (512x512 output)
verdict: CONDITIONAL
effect: Dropping an algebraically unused zero/padding row (M=2 -> M=1) alters backend GEMM/GEMV lowering and reduction order, failing exact RGB parity across 40 denoising steps (111,340 changed pixels, max uint8 channel delta 25) with no accepted speedup.
model-scope: diffusion transformers and conditioned models with small-M linear projections
preconditions: Input matrix contains algebraically independent unused/zero rows; GPU runtime dispatches different GEMV/GEMM kernels based on `M`; output requires strict numerical or bit-exact parity.
failure-modes: Assuming mathematical row independence guarantees identical GPU floating-point outputs across `M=2 -> M=1`; attributing divergence to a guessed kernel without verifying which kernel executed; relaxing exact parity bars based on visual similarity.
---

## Hardware & Mathematical Mechanism

Although matrix multiplication `Y = X W` is mathematically independent across rows of `X` (so row `0` of `[x_0; 0] @ W` equals `[x_0] @ W` in exact real arithmetic), GPU linear-algebra runtimes dispatch fundamentally different kernels and reduction trees as `M` crosses shape thresholds (specifically `M = 1` GEMV vs `M >= 2` tiled GEMM):

```text
M = 2:  tiled GEMM (e.g. K-tile blocking, SIMD-group MMA accumulation order)
M = 1:  specialized GEMV / split-K warp reduction (different FMA grouping & rounding)
```

In a 40-step iterative diffusion denoiser (`512x512`), pruning the unused second row of a 2-row conditioning embedding (`[t_sampled; 0] -> [t_sampled]`) introduces tiny floating-point ULP perturbations at step 1 that amplify nonlinearly across 40 denoising steps, producing `111,340` altered output pixels and a maximum `uint8` channel delta of `25` despite clean execution.

## Actionable Rule

1. Never treat `M`-dimension pruning (removing unused/dummy rows) as automatically bit-preserving on GPUs whose kernel dispatch depends on `M`.
2. Before adopting row pruning, inspect the actual dispatched kernel symbols for `M = 2` vs `M = 1` and verify bit/ULP parity at the exact conditioning output seam AND across the full multi-step pipeline output.
3. If strict bit-exactness is required, either retain the original `M` shape or explicitly dispatch the identical per-row reduction kernel across both shapes.

## Verification & Falsifier

- Compare conditioning projection outputs directly (`max|Δ|`, differing element count) and final decoded outputs across full denoising trajectories against the unmodified reference.
- Log dispatched GPU kernel names for both `M = 2` and `M = 1` to prove whether kernel lowering changed rather than guessing the root cause.
- Falsifier: if the target workload has an explicit tolerance budget (not bit-exact) and `M = 1` measurably reduces end-to-end latency within that tolerance, row pruning becomes viable; under exact parity gates, any kernel-dispatch rounding shift disqualifies it.

## Pitfalls

- Multi-step diffusion loops exponentially amplify 1-ULP conditioning differences over 20-50 denoising steps; single-op error appearing small (`1e-4`) can still shift dozens of `uint8` RGB levels at the final decoded image.
- Visual inspection ("images look similar") is not a valid substitute for quantitative numerical parity checks.

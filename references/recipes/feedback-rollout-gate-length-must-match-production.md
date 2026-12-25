---
id: feedback-rollout-gate-length-must-match-production
op: e2e.pipeline
technique: rollout-length-matched-parity-verification
bottleneck: accuracy-parity
hardware: NVIDIA sm_100 (Blackwell) (generalizes to any GPU architecture)
regime: autoregressive or diffusion-forcing feedback rollouts where step t output feeds step t+1, under any optimization that changes GEMM/attention tensor shapes
verdict: CONDITIONAL
effect: A shape-changing optimization (incremental M=1 vs full M=32) scored rel-L2 0.000e+00 (0/24.88M bytes differing) on a 36-frame validation gate yet diverged to rel-L2 1.637e-01 (worst frame 3.969e-01 at frame 142; 43.55% of 138.24M bytes differing) on the 200-frame production rollout due to a single 9.537e-07 reduction-order difference on one K=25 linear layer.
model-scope: feedback rollouts where output feeds back as next input (world models, autoregressive video/diffusion denoisers, iterative solvers)
preconditions: optimization changes tensor shapes (batch/sequence retiling, incremental vs full execution, bucketing) rather than replaying identical kernels; validation horizon is shorter than production rollout horizon
failure-modes: shipping a shape-changing optimization after passing a short gate that reads exact 0.000e+00; conflating "bit-identical on a finite test trace" with "bit-identical by construction"; relying solely on sparse real inputs that mask reduction-order sensitivity until late rollout steps
---

## Hardware & Mathematical Mechanism

Unlike optimizations that replay identical kernels on identical shapes (graph capture, exact constant hoisting), any optimization that changes tensor dimensions $M$ or $N$ (e.g., incremental `M=1` vs. full-window `M=32`) causes vendor tiled GEMM and attention libraries to select a **different kernel binary** with a different K-reduction tree.

Floating-point addition is non-associative, and whether two reduction trees disagree by 1 ULP is **input-dependent**:
- On sparse real conditioning vectors, zero entries collapse sub-sums so both kernels can agree bit-for-bit across dozens of steps (here: `rel-L2 = 0.000e+00`, `0 / 24,883,200` decoded bytes differing through frame 36).
- The first step whose dense non-zero activations trigger a 1-ULP rounding difference ($\Delta = 9.537 \times 10^{-7}$ in an FP32/BF16 linear layer with $K=25, N=1024$ run at $M=1$ vs $M=32$) injects an initial-condition perturbation into a chaotic feedback loop $x_{t+1} = F(x_t)$.
- Over the remaining horizon, exponential amplification drives divergence to `rel-L2 = 1.637e-01`, worst single frame `3.969e-01` (frame 142), with `43.55%` of `138,240,000` bytes differing at 200 frames.

## Actionable Rule

1. **Match validation horizon to production horizon:** For any shape-changing candidate on a feedback rollout, execute the parity gate at the full declared production length (e.g., 200 frames, never a 36-frame proxy).
2. **Run a dense out-of-distribution (OOD) probe first:** Feed synthetic dense i.i.d. random latents and conditioning vectors through both full-shape and changed-shape paths for a few steps; dense random values break sparsity masking and expose reduction-order mismatches in seconds (catching 3/10 failing steps immediately when real inputs still read zero).
3. **Bisect to the first diverging operator:** Hook every layer in execution order, run full-shape and changed-shape paths on identical inputs, slice matching positions, and locate the first module with `max |delta| > 0`.
4. **Restore exactness structurally:** Either keep the offending op on the identical kernel/shape or reuse/memoize its loop-invariant row directly from the full-shape pass (restoring 10/10 synthetic probes and `0.000e+00` at 200 frames).

## Verification & Falsifier

- Positive verification requires `rel-L2 == 0.0` across both the full production rollout length and 10/10 dense synthetic random-input probes.
- Falsifier: if a dense random-input probe shows any non-zero difference (`max |delta| > 0`) on any submodule, the candidate is *not* bit-identical by construction regardless of a `0.000e+00` reading on a short real trace.

## Pitfalls

- Treating `0.000e+00` on a short gate as proof of mathematical equivalence; on sparse inputs it merely proves divergence has not yet triggered.
- Judging rollout drift solely by a trajectory-averaged L2 norm, which dilutes late-frame collapse across early identical frames; always inspect worst-single-frame error and differing-byte fraction as well.
- Assuming tiny inner-dimension layers ($K = 25$) are immune to GEMM kernel-selection rounding differences across $M = 1$ vs $M = 32$.

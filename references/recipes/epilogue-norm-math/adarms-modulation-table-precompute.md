---
id: adarms-modulation-table-precompute
op: rmsnorm.conditioned
technique: schedule-invariant-modulation-hoist
bottleneck: memory-bandwidth
hardware: NVIDIA sm_87 (Ampere) / NVIDIA sm_100 (Blackwell)
regime: iterative flow-matching / diffusion denoising, B=1, fixed N steps, AdaLN/AdaRMS norms under GPU graph replay
verdict: WIN
effect: Hoisting deterministic per-step conditioning projections out of captured denoise loops eliminates redundant weight-matrix reads (~2.33 GB over 370 tiny GEMMs on sm_87: 144.5 -> 128.5 ms stage, +11.1%; 388 MiB x 9 steps on sm_100: 600.5 -> 65.8 us/frame, +1.87% e2e) with 0.0 numerical drift.
model-scope: iterative diffusion / flow-matching transformers with conditioned AdaLN/AdaRMS modulation
preconditions: Conditioning input `cond[i]` (or an additive component of it) is deterministic across the step schedule; modulation is a fixed linear map `dense(cond[i])`; denoise loop runs under GPU graph replay or is weight-bandwidth-bound on small-M projections.
failure-modes: Data-dependent conditioning (e.g. guidance reading sample `x_t`) breaks loop invariance; step count exceeding precomputed table bounds causes OOB gather; switching the GEMM batching axis (batched/grouped GEMM over stacked weights) perturbs bit-level outputs.
---

## Hardware & Mathematical Mechanism

An AdaLN/AdaRMS denoising block recomputes `mod[i] = W_mod * cond[i] + b_mod` inside every conditioned norm on every denoising step `i in [0, N-1]`. Even when the denoising step is captured in a GPU graph (which eliminates CPU launch overhead), graph replay still pays the full DRAM weight-read time on every step:

```text
T_recompute = N_steps * N_sites * Bytes(W_mod) / BW_DRAM
T_hoisted   = T_precompute_once + N_steps * N_sites * Bytes(mod_row) / BW_L2
```

Because `Bytes(W_mod) >> Bytes(mod_row)` (by factor `K`, typically `1024x`), precomputing the `(N_steps, mod_dim)` table once before the denoising loop replaces `N_steps` DRAM weight sweeps with an L2-resident `index_select(step_idx)` gather:

| Architecture & Shape | Per-Step Weight Traffic | Stage / Op Time | E2E Impact | Numerical Drift |
| --- | --- | --- | --- | --- |
| `sm_87`, 37 sites x 10 steps (`1024 -> 3072`) | `~2.33 GB` across 370 GEMMs | `144.5 -> 128.5 ms` (`+11.1%`) | `367.3 -> 351.9 ms` (`+4.2%`) | `max\|Δ\| = 0.0` |
| `sm_100`, 33 sites N-concat (`K=1024, N=198656`) x 9 steps | `388 MiB` re-read 9x/frame | `600.5 -> 65.8 us/frame` (`9.1x`) | `28.63 -> 28.09 ms/frame` (`+1.87%`) | `rel-L2 = 0.0` |

Two structural nuances govern applicability:
1. **Partial schedule invariance:** When conditioning decomposes additively as `c(t, a) = t_embed(t) + ext_cond(a)`, hoist the purely schedule-dependent `t_embed(t)` across frames/batches and only project the dynamic `ext_cond(a)` once per frame with `M = N_steps` stacked rows (on `sm_100`, splitting out `t_embed(t)` lifted e2e gain from `+1.59%` to `+1.87%`).
2. **M-widening vs batching-axis parity:** Stacking `N_steps` conditioning vectors into one `M = N_steps` GEMM reads `W_mod` once. On `sm_100` (`K=1024, N=198656`), `M=5` and `M=9` remained bitwise identical to `M=1` (`0 / 1,787,904` differing elements), whereas changing the *batching axis* (batched/grouped GEMM over stacked site weights) perturbed `~24.7%` of elements.

## Actionable Rule

1. Identify every conditioned-norm linear projection whose input depends only on the step index (or splits linearly into schedule-only + per-frame terms).
2. Precompute the `(N_steps, mod_dim)` modulation table outside the captured loop—either by M-stacking all `N_steps` conditioning vectors into a single weight-streaming GEMM (if bitwise parity passes on the target shape) or via `N_steps` individual `M=1` GEMMs when strict bitwise equivalence is required.
3. Keep the precomputed table and a persistent device `step_idx` buffer at fixed device addresses across GPU graph replays so the captured step executes only an `index_select` gather.

## Verification & Falsifier

- Measure DRAM bytes and kernel time for the denoising stage with `nsys` / `ncu`; verify `dram__bytes_read` drops by `(N_steps - 1) * Bytes(W_mod)`.
- Compare hoisted vs inline modulation tensors across all sites and steps (`max|Δ| == 0.0` for bitwise parity, or `< 1 ULP` if M-stacked GEMM selects a different reduction order).
- Falsifier: if per-step conditioning reads dynamic activation state `x_t`, the projection is not loop-invariant and hoisting produces immediate divergence.

## Pitfalls

- Graph capture removes launch latency, not DRAM bandwidth time; never assume a captured graph makes redundant small-M GEMMs free.
- Always clamp or rebuild the modulation table if the runtime schedule length can exceed the preallocated `N_steps` row count.
- Do not assume M-stacked GEMMs are universally bitwise identical to `M=1` across all tile schedules and architectures; verify per `(M, N, K)` shape before relaxing from `M=1` table construction.

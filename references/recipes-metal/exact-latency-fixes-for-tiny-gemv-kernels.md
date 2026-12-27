---
id: exact-latency-fixes-for-tiny-gemv-kernels
op: gemm.gemv_tiny
technique: static-weight-coalescing-and-register-prefetch
bottleneck: memory-latency
hardware: Apple Silicon unified-memory GPU (80-core) / small-grid GPU kernels
regime: B=1 decode and small-M speculative verify (L=1..3) with few-microsecond, few-threadgroup BF16 GEMV (K=2304, N=64) and per-row depth-mixing reductions
verdict: WIN
effect: Coalescing static BF16 weights into 16-byte lane chunks cuts transposed GEMV latency 2.13x (11.72 -> 5.49 us) and upfront register prefetch cuts row-reduction latency 1.21x (6.32 -> 5.24 us), both bitwise exact, delivering +1.80% and +1.46% short-context decode TPOT (-1.58% full suite).
model-scope: decoders with many small-grid static-weight GEMVs or per-row reductions on the decode hot path
preconditions: Differential ablation proves memory-load stride or sequential load rounds dominate latency; weight matrix is static so offline permutation is legal; reduction order and widening arithmetic stay textually identical; shapes satisfy alignment (`K % (64 * U) == 0`, `H % 256 == 0`, `rows <= 8`).
failure-modes: Guessing threadgroup counts, unroll factors (U >= 9 spikes registers), or shared-memory staging without ablation; expecting fixed per-call savings to scale at 100K context where attention dominates; tuning kernels already near the hardware minimum dependent-dispatch floor (~2.8 us).
---

## Hardware & Mathematical Mechanism

At `M = 1..3`, tiny decode kernels launch only a handful of threadgroups and take a few microseconds each—collectively consuming `~2.0 ms` of a `~22 ms` short-context step despite a `~0.1 ms` bandwidth floor. They are **memory-latency / stride-bound**, not bandwidth-bound.

Diagnosing them requires cold-cache, GPU-ahead dependent-chain timing (preceding the chain with an `~8 ms` GPU spin + `512 MB` cache-eviction write so host encode is hidden and weights start cold) paired with three micro-ablations (constant loads, no reduction, no vector loads):

1. **Strided transposed GEMV (`W: [K=2304, N=64]` BF16, `128 B/row`, `11.72 us`, `~46 GB/s`):**
   - Constant-weight ablation dropped time `11.3 -> 5.1 us`, whereas removing the shuffle tree (`11.2 us`) or `x` loads (`10.9 us`) had negligible effect. Cause: each lane issued 2-byte scalar weight loads at a 128-byte stride.
   - **Exact Fix 1 (static lane-coalesced layout):** Permute static `BF16` weights once at load time so each lane reads 16-byte chunks and 32 SIMD lanes read 512 contiguous bytes:
     ```text
     P[b, g, j, t*4 + cn, v] = W[b, (2*j + v/4)*32 + t*4 + v%4, g*4 + cn],  v in 0..7
     ```
     Widen via exact `BF16 -> FP32` bit shift (`as_type<float>(w << 16)` and `& 0xFFFF0000`) while keeping accumulation order, shuffle tree, and epilogue textually identical -> **bitwise exact**, `11.72 -> 5.49 us` (`11.01 -> 5.33 us` at `M=1`).
2. **Per-row depth-mixing reduction (`1` threadgroup/row, `6.32 us`):**
   - No-load ablation dropped time to `4.2 us`; no-reduction ablation only to `5.9 us`. Cause: `H / TG` serial memory-load latency rounds.
   - **Exact Fix 2 (upfront register prefetch):** Issue all phase-1 loads into registers before the first accumulate—collapsing `H / TG` sequential memory rounds into one overlapping flight window—and reuse those registers in phase 2 with identical `simd_sum` and reduction order -> **bitwise exact**, `6.32 -> 5.24 us`.

## Actionable Rule

1. Time tiny decode kernels in GPU-ahead, cache-evicted dependent chains and run constant-load / no-reduction / no-input-load ablations before writing optimized variants.
2. Fix only what ablation names: change **memory layout** (static weight permutation into 16-byte contiguous lane chunks) or **load scheduling** (upfront register prefetch) without modifying a single floating-point reduction order.
3. Gate the specialized kernel strictly by shape (`K % (64 * U) == 0`, `rows <= 8`, `H % 256 == 0`) and keep unroll modest (`U = 6`; `U = 9/12/24` regressed via register pressure).

## Verification & Falsifier

- Assert exact bitwise equality (`max|Δ| == 0.0`) across all test shapes and multi-step autoregressive decode before timing.
- Confirm latency drops in GPU-ahead cold-cache dependent chains (`11.72 -> 5.49 us`, `6.32 -> 5.24 us`) and in paired e2e decode (`+1.80%`, `+1.46%` at `1K` context).
- Falsifier: if constant-load ablation does not significantly cut kernel runtime, the kernel is dispatch- or compute-bound and weight relayout/prefetch will not pay.

## Pitfalls

- Blindly adding `4x` threadgroups, deeper unrolls (`U = 9, 12, 24`), `TN = 2`, or staging `x` in shared/threadgroup memory proved neutral or slower on tiny GEMVs.
- Savings are fixed per call; at `100K` context where KV attention dominates, e2e relative TPOT gains shrink sharply (`-1.25% / -0.09%`).
- Once tiny kernels reach `~5 us` on hardware with a `~2.8 us` minimum dependent-dispatch floor, further gains require eliminating dispatches rather than micro-tuning kernel bodies.

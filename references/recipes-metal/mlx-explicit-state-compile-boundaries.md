---
id: mlx-explicit-state-compile-boundaries
op: e2e.pipeline
technique: graph-capture
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (M1-M5)
regime: lazy-graph compilation scopes (single op -> decoder block -> multi-step predictor -> whole forward/frame) across decode and prefill (B=1, T=1..3514)
verdict: CONDITIONAL
effect: Passing weights, KV/recurrent state, offsets, and RNG as explicit functional inputs/outputs makes compiled graph boundaries auditable and byte-exact, yet shrinking host graph-construction time (0.174 -> 0.062 ms) fails to yield net wins when GPU work is 58-650 ms (geo-mean -0.27%, worst arm -5.3%) and incurs 811-2,178 ms first-use trace overhead.
model-scope: dense GQA decoder, hybrid linear-attention decoder, diffusion transformer, or multi-stage codec/TTS model
preconditions: exact state ABI, dtype casts, and operation ordering preserved; all mutable states (KV caches, recurrent states, step offsets, RNG) passed explicitly as inputs and returned as outputs; dynamic host syncs (e.g., GPU cumsum + host scalar readback) removed from traced body
failure-modes: treating graph compilation as fusion into one physical kernel; hiding mutable KV/parameter state inside closures (causing silent parameter-identity mutation or stale capture); assuming reduced host construction time produces an end-to-end win when GPU compute dominates; mistaking p > 0.05 or zero-error parity for performance admission
---

## Hardware & Mathematical Mechanism
Lazy-graph compilation on unified-memory GPUs forms a **scope ladder**, not a binary toggle:
1. **Sub-block scope** (e.g., GDN-only or MLP-only).
2. **Single decoder block scope** (input norm + mixer + residual + post norm + MLP + residual, with explicit KV/recurrent arrays + offset).
3. **Multi-step inner loop scope** (e.g., 15 residual-codebook predictor steps with frame-local scratch KV and explicit RNG state).
4. **Whole-forward / whole-frame scope** (all layers + sampling + next-input + KV publication).

Passing every weight tensor, KV/recurrent cache buffer, sequence offset, and RNG state as **explicit functional arguments and return values** prevents hidden closure capture from mutating parameter identities or masking lifetime bugs. It also forces elimination of host-blocking control flow inside the traced body (for example, replacing device `cumsum` + host scalar readback with static split sizes and ordered gathers).

However, **compilation primarily shrinks host graph-construction overhead, not GPU memory bandwidth or ALU time**. Measured on a 9B affine-Q4 hybrid decoder block (`T = 405 / 1873 / 3514`):
- Host graph construction fell `0.174 -> 0.062 ms` (`-0.112 ms`).
- GPU completed work was `58–650 ms`, so `-0.112 ms` was `< 0.2%` of runtime.
- Compiled kernel layout/scheduling perturbations resulted in `-0.272%` geometric-mean slowdown across 6 cells (`+2.29% / +0.23% / 0.00%` on GDN; `-5.32% / -2.44% / -0.03%` on full attention).
- First-use trace/compile latency jumped `185 -> 2,178 ms` (GDN) and `202 -> 811 ms` (attention).

Larger whole-step or whole-frame scopes can show positive gains (`+1.5%..+13.6%` in tightly launch-bound single-token decode or multi-step codec frames), but only when total host-construction savings across many tiny ops outweigh trace overhead and scheduling shifts.

## Actionable Rule
1. Make every compiled scope a pure functional boundary: pass weights, full-capacity KV/recurrent states, array offsets, and RNG states explicitly as inputs and return updated states explicitly; restore any temporary module bindings in a cleanup block so original parameter buffer identities never mutate.
2. Separate correctness qualification from speed admission: verify byte-exact outputs/states across all shapes first, then require a positive paired speedup across every target cell before promoting a wider compile scope.
3. Check the Amdahl ceiling before widening scope: if host construction time is $< 1\%$ of completed GPU work (`t_host << t_gpu`), graph compilation alone cannot beat GPU-bound kernels.
4. Keep dynamic termination checks (such as EOS host checks) and first-use compilation outside steady-state hot loops, while ensuring terminal/capped-frame work is timed honestly.

## Verification & Falsifier
- Run an A/A null calibration on identical source before claiming small graph-compile deltas (thermal/memory noise on unified-memory laptops frequently exceeds 1–2% and can fail A/A).
- Verify parameter buffer identity preservation, exact state updates across multi-step rollouts, and zero host-readback syncs inside the compiled graph.

## Pitfalls
- Assuming a compiled block fuses into a single monolithic GPU kernel; elementwise ops may fuse while GEMMs and attention still dispatch separate kernels whose schedule can slightly regress.
- Hiding mutable KV buffers in captured closures, making state ownership untraceable and breaking multi-request isolation.
- Generalizing a non-causal classification whole-forward compile win to causal autoregressive decode with dynamic KV updates.

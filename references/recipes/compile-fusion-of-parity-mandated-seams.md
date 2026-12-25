---
id: compile-fusion-of-parity-mandated-seams
op: rmsnorm+rope
technique: graph-compiler-fusion-preserving-cast-order
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (M1 Pro 14-core, M4)
regime: autoregressive decode, B=1, fixed decode tensor shapes, prompt=512..4096, dispatch-bound step
verdict: WIN
effect: Compiling explicit parity-mandated elementwise chains (RMSNorm/RoPE/block seams) without reverting to vendor fused ops cut non-view graph primitives 1748 -> 1071 (-38.7%) and decode latency 15.18 -> 13.15 ms/token (-13.39%) on M1 Pro (+5.21% on M4, +2.10% additional for full stateful decoder block), at +99..178 MiB peak memory.
model-scope: dense GQA / MHA transformer decoders
preconditions: numerical parity requires an explicit elementwise + cast sequence instead of a vendor fused kernel; decode step is dispatch-bound (measured per-dispatch cost x elementwise op count is a large share of step time); graph compiler preserves exact operation and cast ordering; decode shapes are static or capacity-bucketed
failure-modes: reverting to a vendor fused kernel that violates cast order (re-breaks parity); compiling across dynamic per-step shapes or dynamic boolean masks (triggers recompilation or freezes stale shapes); projecting end-to-end speedup linearly from primitive-count reduction; ignoring compiled-graph buffer residency overhead under tight memory budgets
---

## Hardware & Mathematical Mechanism

Replacing a vendor fused norm/RoPE kernel with an explicit cast-exact sequence preserves cross-backend numerical parity, but explodes kernel count. On a dispatch-bound decode step (M1 Pro, B=1), 1,748 non-view primitives contained 1,353 tiny elementwise ops (`Multiply`, `AsType`, `Add`, `Square`, `Sum`, `Rsqrt`, `Negative`, `Full`) at a measured $t_{\text{disp}} = 2.963\text{ us}$ per dependent-chain dispatch ($R^2 = 0.9998$):

$$t_{\text{dispatch\_elem}} = 1353 \times 2.963\text{ us} = 4.009\text{ ms} \quad (26.0\%\text{ of } 15.427\text{ ms step; bytes floor} = 6.619\text{ ms})$$

A graph compiler fuses the explicit chain *in the exact cast and arithmetic order specified*, preserving numerical identity while collapsing 677 primitives ($677 \times 2.963\text{ us} = 2.006\text{ ms}$ predicted vs $1.960\text{ ms}$ measured, $2.3\%$ error).

Three scaling laws govern follow-up fusion:
1. **Bytes-floor crossover:** After the first fusion pass cut step time $15.427 \to 13.148\text{ ms}$, the $6.619\text{ ms}$ bytes floor rose from $42.9\%$ to $50.3\%$ of total latency, shifting the step toward bandwidth-bound.
2. **Sub-linear realization:** Launch-count cuts realize strictly less than $100\%$ of naive primitive-count projections (a later 225-kernel / $5.73\%$ primitive cut delivered $\sim 3.7\%$ end-to-end, a $65\%$ realization).
3. **Boundary scope tradeoffs (M4 measurements):** Local parity-seam compilation delivered $+5.21\%$ ($17.59 \to 16.77\text{ ms/token}$, $+99.2\text{ MiB}$ peak). Compiling a complete explicit-state decoder block (input norm through residual with capacity-specialized masking and array-valued moving KV offsets, keeping cache growth outside) delivered an additional $+2.10\%$ ($19.17 \to 18.72\text{ ms/token}$, $+48\text{ B}$ peak). Narrower prefix/tail fragments ($-0.61\%$ to $+0.88\%$) and monolithic whole-step compilation ($-0.52\%$ to $+0.91\%$) yielded marginal or inconsistent gains. On a 2B dense model at 4K context, combined local compilation plus precomputed position tables delivered $+2.50\%\text{--}3.49\%$.

## Actionable Rule

1. Measure per-dispatch latency ($t_{\text{disp}}$) on a synthetic dependent chain, count elementwise primitives per decode step, and compute the bytes floor before fusing; proceed only when dispatch overhead is a material fraction of step time.
2. Compile the explicit parity-exact subgraph rather than restoring a cast-divergent vendor fused kernel; confirm the compiler fuses without reordering FP32/BF16 casts.
3. Size the *fusable* subset (accounting for reduction and common-subexpression-elimination barriers), not total surviving primitives, and treat a census figure as an upper bound rather than expected end-to-end gain.
4. When widening scope to a full decoder block, pass explicit KV state tensors and array-valued moving indices with capacity-bucketed static shapes so traces specialize once without dynamic boolean-mask shape thrashing.

## Verification & Falsifier

- Verify bit-exact or anchor-unchanged parity on teacher-forced, batched sequential, and split-prefill evaluations, plus a negative control that convicts on perturbation.
- Validate the dispatch model: compare $(\Delta N_{\text{primitives}} \cdot t_{\text{disp}})$ against measured step delta across alternating paired A/B blocks, and record peak unified-memory delta (`+177.80 MiB` on M1 Pro; `+99.18 MiB` on M4).
- Falsifier: if compiled traces recompile per token (checked via compilation counter / trace cache hits) or if the step is already bytes-bound ($t_{\text{bytes}} > 0.7\,t_{\text{step}}$), abandon further elementwise graph fusion and target memory traffic instead.

## Pitfalls

- Subtracting a total-primitive cut from an elementwise-only primitive count overestimates remaining fusable work.
- Treating a compiler CSE or reduction barrier as permanently impassable; restructuring graph wiring can defeat specific CSE barriers, so record barriers as properties of the tested formulation rather than hard hardware limits.
- Attempting shapeless/dynamic compilation across a step-varying boolean attention mask; it freezes the first context length or breaks correctness—use static capacity buckets with explicit array offsets instead.
- Ignoring the memory footprint of compiled intermediate buffers (`+100..180 MiB`) on memory-constrained devices.

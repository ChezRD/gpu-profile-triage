---
id: batch-token-independent-projections-around-causal-state
op: gemm.projection
technique: scheduling
bottleneck: compute-bound
hardware: NVIDIA sm_89 (Ada)
regime: single-sequence prefill (B=1) in hybrid linear-attention + full-attention decoders with layer-major 64-row causal tiles
verdict: WIN
effect: Batching token-independent input/output projections to M=64 (and M=8 for serial recurrent projections) around token-ordered causal/recurrent state cuts TTFT by 45.47% (4.260 s -> 2.323 s), followed by -9.13% on recurrent projections and -6.61% to -8.25% on role-selective tail batching while preserving exact output trajectories.
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder
preconditions: tile input activations are materialized before projection; projection rows are strictly token-independent; recurrent state transitions and causal KV updates preserve exact token order; weight preparation + execution clears end-to-end latency bar
failure-modes: widening per-thread accumulator vectors in direct-dequant kernels crosses register/occupancy cliffs (45 -> 148 regs at M=40 causes 2.33x slowdown despite 0 B stack/local spills); batching state transitions alters causal semantics; batching sensitive down-projections causes autoregressive token divergence even when layer cosine > 0.999
---

## Hardware & Mathematical Mechanism
In a causal hybrid transformer layer (linear-attention/GDN recurrence or causal self-attention), the layer decomposes into three dependency regions for a tile of $T$ tokens:
1. **Pre-state projections** ($Q, K, V, Z$ or $a, b$): purely row-independent linear maps $Y = XW^\top$ once tile input $X \in \mathbb{R}^{T \times K}$ exists.
2. **Causal state core**: recurrent state update $S_t = f(S_{t-1}, q_t, k_t, v_t)$ or causal KV attention—must execute in strict token order.
3. **Post-state output projection** ($O_{\text{proj}}$): row-independent once all $T$ ordered causal outputs are materialized.

Executing pre- and post-state projections at small $M$ (e.g., $M=1$ GEMV or $M=8$) repeatedly streams weights $W$ from DRAM per small group:
$$\text{Arithmetic Intensity}(M) \approx \frac{2 M N K}{\text{bytes}(W) + \text{bytes}(X) + \text{bytes}(Y)} \propto M \quad (M \ll N, K)$$
Raising $M$ from $8 \to 64$ amortizes weight DRAM bandwidth by up to $8\times$ and moves W4A16 MMA kernels from memory-bound toward compute-bound, while leaving causal semantics untouched.

Measured progression on a 27B hybrid decoder (48 linear-attention + 16 full-attention layers, 1024-token body + 40-token tail):

| Stage & Boundary | Baseline | Batched | Effect | Bottleneck After |
|---|---:|---:|---|---|
| First 1K mixer projections ($M=8 \to 64$) | 4.260 s TTFT | 2.323 s TTFT | -45.47% TTFT | Ordered GDN recurrence (0.446 s) |
| GDN $a,b$ projections (serial $M=1 \to M=8$) | 2.036 s TTFT | 1.850 s TTFT | -9.13% TTFT | Tail projections + recurrence |
| Direct-dequant tail widen ($M=8 \to 40$, 148 regs) | 269.4 ms | 627.2 ms | +132.8% (ANTI) | Occupancy collapse |
| Direct-dequant tail widen ($M=8 \to 16$, 54 regs) | 270.6 ms | 272.7 ms | +0.79% (ANTI) | Marginal reg pressure |
| Enclosing padded $M=64$ mixer-only tail | 1.490 s TTFT | 1.392 s TTFT | -6.61% TTFT | MLP gate/up tail |
| Role-selective MLP gate/up padded $M=64$ (down kept $M=8$) | — | — | -8.25% TTFT | Balanced |

**Hardware transfer note (unified-memory GPU):** Widening projection reduction width across a multi-row causal verifier on a 2B BF16 decoder caused language-accuracy degradation (429/433 vs 430/433) and $2.26\times$ overhead when naively batched, whereas keeping uniform $M=1$ per-row reductions while batching shared-weight vector reads recovered 67.8–68.3% latency with exact accuracy parity.

## Actionable Rule
1. Partition every mixer and MLP block into token-independent projections and token-ordered state updates; batch only pre-state projections and post-state output projections across the tile.
2. Never assume larger $M$ is monotonically faster in direct-dequant kernels with per-token thread accumulators: check compiled register count and occupancy (`REG`, `STACK`, `LOCAL`) alongside role-weighted timings before changing batch width.
3. For remainder tails, extend the enclosing layer-major schedule (paying weight preparation once) rather than issuing an isolated small-tile prepare + GEMM.
4. Separate role families (mixer vs MLP gate/up vs MLP down) during numerical qualification: keep sensitive projections (such as MLP down) on the incumbent reduction order if widening induces token divergence.
5. Re-profile immediately after promoting a batching win—the bottleneck shifts (e.g., from projections to ordered recurrence), invalidating earlier priority rankings.

## Verification & Falsifier
- Profile with `nsys` to confirm small-$M$ projection kernel time collapses and identify the new dominant kernel post-promotion.
- Inspect SASS/ptxas resource usage (`cuobjdump --dump-resource-usage` or `ncu`) to verify widening $M$ does not cross a register-file occupancy cliff even when local/stack spills remain `0 B`.
- Gate each role family independently with both numerical component tolerances (`cos >= 0.999`, `rel-L2 <= 0.005`, bitwise cache copies) and exact end-to-end greedy token trajectory matching (do not demand bitwise equality across different MMA tile shapes, only semantic/trajectory fidelity).

## Pitfalls
- Treating `0 B` stack/local spills as proof of good parallelism: jumping from 45 to 148 registers/thread halved occupancy enough to cause a $2.33\times$ regression with zero spills.
- Batching mixer + MLP all at once without role isolation, allowing MLP down-projection rounding drift to invalidate an otherwise exact mixer speedup.
- Timing GEMM execution without amortizing or including tile layout/weight preparation cost.

# `dspine-adjacent-causal-injection-block-drafting`

- **Op:** `decode.speculative-draft`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Propagating predecessor predictions into adjacent positions at every layer of a parallel block-diffusion drafter (gated adjacent causal injection across depth + unified target-embedding transfer space + transition cache) eliminates intra-block token inconsistencies and lifts mean acceptance length `+27.8%` (`3.77 -> 4.82`) and throughput `>23%` over vanilla single-pass block drafting.

## Mechanism & Math
Vanilla single-pass parallel block-diffusion drafters predict all block tokens `[t+1, ..., t+B]` simultaneously from masked inputs (`[anchor, MASK, ..., MASK]`). Because each masked slot picks its token independently without seeing what its immediate predecessor actually selected, intra-block contradictions frequently occur (e.g., mutually incompatible syntax or subword splits), truncating the left-to-right accepted prefix. Appending a serial module only *after* the parallel backbone restricts predecessor-to-successor feature flow to the final layer.

**DSpine** (*Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding*, 2026) unfolds causal conditioning **through network depth** while preserving single-pass parallel execution:
1. **Gated Adjacent Causal Injection Through Depth:** At every draft layer $\ell \in \{1..L\}$, a lightweight bridge projects position $i$'s hidden state into the transfer space and injects it via a learned gate into position $i+1$ (`0 -> 1 -> 2 -> ... -> B-1`). Across $L$ layers, information propagates causally down the block spine in parallel with zero extra sequential token steps.
2. **Unified Transfer Space & Layer-Wise Supervision:** Anchoring the bridge transfer space to the target model's output embedding geometry and supervising intermediate layers ensures even shallow layers emit recoverable token features that downstream positions can condition on.
3. **Transition Cache & Synergistic Dual Anchoring:** Fused bridge/injection kernels plus a transition cache keep per-layer bridge overhead tiny. Because causal features flow strictly along `0 -> 1 -> 2 -> ... -> B-1`, supplying a confirmed real token `T1_mtp` at position `1` (see [dmtp-cooperative-mtp-anchor-feeding-and-stream-overlap](dmtp-cooperative-mtp-anchor-feeding-and-stream-overlap.md)) compounds accuracy across every downstream slot `t+2..t+B`.

## Actionable Rule
1. Prefer depth-wise gated adjacent causal injection (DSpine-style bridge) over unconditioned parallel block diffusion whenever single-pass block drafting exhibits high token-1 acceptance but rapid drop-off at positions `t+2..t+8` due to intra-block incoherence.
2. Fuse the adjacent shift-and-gate bridge with layer RMSNorm / residual add in registers/SMEM so `0 -> 1 -> ... -> B-1` propagation adds zero standalone tiny-grid glue launches or FP16 DRAM round-trips.
3. Pair with DMTP dual-anchor feeding (`[next_id, T1_mtp, MASK, ...]`) so the depth-wise bridge starts from two concrete token embeddings instead of one.

## Verification & Falsifier
- **Evidence:** Across 7 standard math/code/chat benchmarks at greedy decoding (`T=0`), DSpine raises mean acceptance length from `3.77` (vanilla block diffusion) to `4.82` (`+27.8%`) on an 8B target, and achieves `>23%` higher end-to-end throughput (`~3.8-4.0×` over autoregressive decode) on a 27B target with a 5-layer parallel drafter on agentic and long-context workloads.
- **Falsifier:** If block size `B` exceeds the bridge depth's effective receptive range or pushes target verification across a batch-tile cliff (see [speculative-tree-tile-cliff-and-marginal-survival-stop](speculative-tree-tile-cliff-and-marginal-survival-stop.md)), verify marginal `Δtau / Δverify_ms` per position and trim unused tail slots.

## Pitfalls
- Implementing the adjacent shift bridge as separate unfused elementwise kernels per layer creates a tiny-grid launch storm (`5-8` extra launches/round) that erodes single-pass latency gains.
- Leaving `MASK` in position `1` when a high-accuracy `T1_mtp` is already available from aux-stream overlap wastes the first hop of the `0 -> 1 -> ... -> B-1` bridge.

# `dmtp-cooperative-mtp-anchor-feeding-and-stream-overlap`

- **Op:** `decode.speculative-draft`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Running a single native Multi-Token Prediction (MTP) root step on an auxiliary CUDA stream hidden behind main-stream recurrent-state commit (`~0.6-0.8 ms` under `~0.9 ms` commit = `0 ms` critical-path latency) feeds a real high-accuracy first token (`T1_mtp`, `~88-92%` top-1) plus top-K fallback branches into parallel block-diffusion drafters (`[next_id, T1_mtp, MASK, ...]`), sharply lowering position-1 block rejection with zero retraining.

## Mechanism & Math
Parallel block-diffusion drafters generate $B$ continuation tokens in one bidirectional forward pass, eliminating sequential draft launches (see [speculative-block-diffusion-kv-conditioning](speculative-block-diffusion-kv-conditioning.md)). However, target verification is strictly left-to-right: if position `1` (`t+1`) is mispredicted, the entire drafted block `t+2..t+B` is discarded regardless of downstream quality. Conversely, native MTP heads (trained jointly with hybrid linear-attention/MoE backbones) deliver high first-token accuracy (`~88-92%` top-1) and strong out-of-distribution robustness, but scaling MTP serially across `K` steps pays linear weight-read latency.

Cooperative **DMTP** (*DMTP: A Better First Token for Block Drafting via MTP*, 2026) combines both strengths in two tiers:
1. **Zero-Training Dual-Anchor Feeding + Aux-Stream Overlap:** At the end of a verify round on hybrid recurrent/attention targets, the main stream spends `~0.8-1.0 ms` committing recurrent state across layers (`48` GDN/SSM layers) while an auxiliary stream runs KV/MTP catchup. Scheduling the 1-step native MTP root forward (`~0.6-0.8 ms`) immediately on `aux_stream` hides its entire execution behind the main-stream state commit (`0 ms` critical-path penalty). Before the parallel block drafter starts, `T1_mtp` (argmax) and its `top-8` candidates are ready:
   - Feed **two real token anchors** instead of one into the parallel block drafter: `[next_id, T1_mtp, MASK_2, ..., MASK_{B-1}]`.
   - In depth-propagating block drafters (see [dspine-adjacent-causal-injection-block-drafting](dspine-adjacent-causal-injection-block-drafting.md)), replacing `MASK_1` with the real embedding of `T1_mtp` shifts the causal bridge forward so positions `t+2..t+15` condition on a concrete high-probability token instead of a mask token.
   - Retain the remaining `top-8` MTP candidates as sibling branches at tree depth `d=0` so a `T1_mtp` miss still recovers accepted tokens inside the same verification batch.
2. **Full DMTP Residual Hidden-State Injection (Optional Lightweight Adapter):** When lightweight training is permitted, injecting the MTP module's internal predictor hidden state alongside `T1_mtp`'s embedding via a small residual adapter further lifts acceptance length over discrete dual-anchor feeding alone.

## Actionable Rule
1. Profile end-of-round overlap in `nsys` first: whenever main-stream state commit / rollback exceeds `~0.6 ms`, schedule the 1-step native MTP root layer on `aux_stream` (synchronized via a CUDA event before block-draft launch, zero host sync) to obtain `T1_mtp` + `top-8` at `~0 ms` critical-path cost.
2. Always evaluate **zero-training dual-anchor `[next_id, T1_mtp, MASK, ...]`** on silicon before training any residual projection adapter, verifying that tree root `d=0` preserves `top-K` MTP fallback branches.
3. Keep stream synchronization strictly event-based (`cudaEventRecord`/`cudaStreamWaitEvent` inside the captured CUDA Graph) — never fall back to default stream `0` or host `cudaStreamSynchronize`.

## Verification & Falsifier
- **Evidence:** DMTP (2026) outperforms both standalone parallel block diffusion and standalone native MTP in accepted token length $\tau$ and serving throughput across large dense/hybrid targets, with largest relative gains on long contexts where position-1 errors otherwise discard entire parallel blocks.
- **Falsifier:** If `aux_stream` MTP root execution spills past main-stream commit (`Δround_ms > 0`) due to SM/DRAM contention with recurrent-state commit, verify via `nsys` that `Δtau / tau > Δround_ms / round_ms`; if `T1_mtp` top-1 accuracy drops below the block drafter's own position-1 accuracy (e.g., heavily domain-shifted adapter without Soft-MTP calibration), disable dual-anchor override or calibrate via [batched-mtp-step2-tree-and-soft-mtp-kl-distillation](batched-mtp-step2-tree-and-soft-mtp-kl-distillation.md).

## Pitfalls
- Launching the MTP root step on the **default stream** serializes against main-stream state commit and turns a `0 ms` hidden overlap into a `+0.7 ms` regression.
- Replacing the entire `d=0` root with a single greedy `T1_mtp` without retaining `top-K` MTP alternatives throws away `~8-12%` of rounds whenever `T1_mtp` is rank 2..8.

---
id: draft-precision-acceptance-is-content-local
op: decode.speculative-draft
technique: draft-layer-precision-scaling
bottleneck: acceptance-rate
hardware: Apple Silicon unified-memory GPU (80-core, 96 GB)
regime: single-batch (B=1) greedy speculative decode (depth 2) with exact verification; 8-bit vs BF16 vs 4-bit draft layers across 1K-100K contexts and 1K-8K output lengths
verdict: ANTI
effect: Raising draft layers from 8-bit to BF16 gained +1.5% tokens/cycle on 256-token screens but averaged ~0% (-0.18..+0.35%) at full 1K-8K lengths while paying +0.11-0.19 ms/cycle everywhere (+0.50..+1.05% worse TPOT); dropping to 4-bit saved only 0.08 ms/cycle on launch-bound layers while hurting acceptance (-1.59% TPOT)
model-scope: speculative decoders with exact verification
preconditions: precision change affects only the draft network (final token distribution fixed by exact verification); draft layers are small enough to be launch-bound
failure-modes: trusting short-window (256-token) acceptance gains on a small prompt set; assuming halving draft weight bytes halves draft latency when per-half-layer fixed launch overhead dominates; misreading packed uint32 quantized weight storage as FP32 bytes; expecting standalone draft fusion savings to survive when GPU draft execution overlaps host verify setup
---

## Hardware & Mathematical Mechanism

Under exact speculative verification, a draft-only precision change cannot alter final output tokens. Its net latency impact decomposes into two terms:

$$\Delta \text{TPOT} \approx \frac{t_{\text{cycle}} + \Delta t_{\text{draft}}}{\alpha + \Delta \alpha} - \frac{t_{\text{cycle}}}{\alpha}$$

1. **Deterministic cost term ($\Delta t_{\text{draft}}$):** Paid on every verify cycle of every prompt.
2. **Content-local acceptance term ($\Delta \alpha$):** Only re-rolls near-tie draft proposals. Over short windows (`256` tokens) of a few prompts, sample variance in $\Delta \alpha$ is huge and unrepresentative of its true mean.

Measured behavior on an 80-core unified-memory GPU (`depth = 2` draft):
- **Short-window illusion (BF16 vs 8-bit g64):** Over 256 tokens at 1K context, BF16 raised tokens/cycle by `+1.5%` (`1.832 -> 1.859`, `+0.75%` TPOT). Across full-length `1K/10K/100K × 1K/8K` runs, $\Delta \alpha$ regressed to `-0.18%..+0.35%` (~0 mean), while the deterministic cost (`+0.11 ms` on a `16.5 ms` 1K cycle = `+0.67%`; `+0.19 ms` on a `21.7 ms` 100K cycle = `+0.88%`) was paid unconditionally — worsening TPOT by `+0.50..+1.05%` in every single cell.
- **Launch-bound draft layers (4-bit vs 8-bit):** Per draft layer, the attention half took `0.143 ms` at 8-bit even though `25 MB` of weights stream in `~0.03 ms`. The MLP half took `0.116 / 0.148 / 0.091 ms` at `8-bit / BF16 / 4-bit` for `64 / 113 / 34 MB`. Roughly `~0.10 ms` per half-layer is fixed launch and glue latency, so halving bytes to 4-bit saved only `0.08 ms/cycle` — far too little to offset its acceptance loss (`-1.59%` TPOT).
- **Hidden overlap:** Exact draft glue fusion saved `0.04-0.06 ms` in an isolated single-buffer benchmark but `~0%` (`+0.010%`) in full decode because GPU draft execution overlapped host construction of the verify command buffer.

## Actionable Rule

1. Decompose and price $\Delta t_{\text{draft}}$ (ms/cycle, both isolated and overlapped in-pipeline) separately from $\Delta \alpha$ (tokens/cycle).
2. Never promote a draft-only precision increase based on short (`<= 256`-token) windows; require full-length acceptance measurements across all context/output cells.
3. Monitor a guard cell where acceptance is flat (e.g. long-context 100K): its TPOT delta accurately forecasts the true end-to-end cost term once short-window acceptance noise washes out.
4. Target draft quantization only at genuinely **byte-bound** draft components (such as a large shared vocabulary output head, where 4-bit saves `~0.6 ms/cycle`), not launch-bound small transformer layers.

## Verification & Falsifier

- Verify actual runtime weight dtype and group size directly in device memory (do not mistake packed `uint32` containers holding 8-bit codes for FP32 parameter sizes).
- Measure tokens/cycle at full output lengths (`1K-8K`) across diverse contexts while verifying exact token-for-token output identity against the unquantized baseline.
- Falsify any draft precision change if `Δt_draft / t_cycle > Δα / α` on full-length cells.

## Pitfalls

- High-variance short windows systematically favor changes that happen to flip a few early proposals while hiding permanent per-cycle latency regressions.
- On high-bandwidth GPUs, small draft transformer layers hit the `~0.10 ms` dispatch floor long before hitting DRAM bandwidth limits; shrinking precision below 8-bit trades away acceptance for negligible wall time.

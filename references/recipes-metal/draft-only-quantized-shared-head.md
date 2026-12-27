---
id: draft-only-quantized-shared-head
op: decode.speculative-draft
technique: draft-only-quantization
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (80-core, 96 GB)
regime: greedy speculative decode (B=1, depth-2 multi-token draft with exact verification), GPU-bound cycle (~17-23 ms) sharing a large BF16 vocabulary head (V=201,024 x H=2,304 = 926 MB)
verdict: CONDITIONAL
effect: Keeping a draft-only Q4 (group-64) copy of the shared lm_head (+0.29 GB) and executing only the k used rows cuts draft head time from ~0.96-1.05 ms to 0.37-0.39 ms (draft propose 2.18 -> 1.56 ms), improving paired TPOT by 3.15% at 1K context and 4.54% at 100K context with 100% byte-identical target outputs.
model-scope: speculative decoder whose drafter shares the target's large unquantized output head (multi-token prediction / shared lm_head)
preconditions: target verification is exact (greedy or exact rejection sampling) so draft precision affects only acceptance rate and never output distribution; cycle is GPU-bandwidth bound; extra unified memory (~0.29 GB) is available for the quantized draft-only copy
failure-modes: slicing rows before quantizing when the BF16 kernel reads full weights regardless of row count (0 ms saved); quantizing the target's own verify head (changes semantics); optimizing acceptance rate instead of net cycle time per accepted token; assuming M=2 quantized outputs match rows 0..1 of M=7
---

## Hardware & Mathematical Mechanism
When a speculative drafter shares the target model's unquantized BF16 `lm_head` ($V = 201{,}024,\; H = 2{,}304 \implies 926\text{ MB}$), every draft step streams nearly 1 GB from memory even if the draft network body itself is tiny. Because exact verification accepts or rejects draft proposals using the **unquantized BF16 target head**, quantizing a separate **draft-only** copy of `lm_head` (plus any folded auxiliary head `[V, rank]`) cannot alter emitted tokens—it only trades draft latency against proposal acceptance rate:
$$\text{TPOT} = \frac{t_{\text{draft}} + t_{\text{verify}}}{\mathbb{E}[\text{accepted tokens per cycle}]}$$

Two kernel-level memory-access behaviors dictate the exact implementation order:
1. **BF16 GEMM is flat across small row counts:** A tiled BF16 kernel streams the 926 MB weight matrix once per call regardless of $M \in \{1, 2, 7\}$ (`7 rows: 1.045 ms`, `2 rows: 0.963 ms`, `1 row: 0.969 ms`). Trimming unused rows in BF16 saves almost nothing (`17.18 -> 17.22 ms` cycle).
2. **Quantized vector-matrix kernels re-read weights per row:** A Q4 group-64 quantized matvec scales with $M$ (`7 rows: 0.690 ms` vs `2 rows: 0.367–0.388 ms`; Q8 group-64 `2 rows: 0.608 ms`). Therefore, **quantize first, then slice to only the $k$ active proposal rows**.

Building the Q4 draft-only head once at load adds $+0.29\text{ GB}$ and cuts draft propose latency from `2.18 -> 1.56 ms` (cycle `17.18 -> 16.50 ms` at 1K, `22.65 -> 22.04 ms` at 100K), delivering `+3.15%` (1K) and `+4.54%` (100K) paired TPOT gains vs `+1.92% / +1.70%` for Q8, with accepted tokens per cycle moving by only `-0.35%..+1.38%`.

## Actionable Rule
1. Inventory all per-cycle weight bytes read by the drafter, explicitly counting shared target heads rather than only the drafter's private checkpoint size.
2. Verify that target verification is exact and the decode cycle is GPU-bound (not hidden behind host dispatch).
3. Benchmark head latency as a function of row count $M$ (one command buffer per eval) to determine whether the BF16 and quantized kernels stream weights once per call or once per row.
4. Materialize a draft-only quantized head (Q4 or Q8) at load time, keep the target head untouched in BF16, and invoke the quantized head only on the $k$ rows actually consumed by the proposal chain.
5. Select bit-width by paired end-to-end TPOT (not isolated acceptance rate), while logging mean accepted tokens per cycle across short and long contexts.

## Verification & Falsifier
- Confirm 100% byte-identical generated token sequences between BF16-draft and quantized-draft runs under exact verification.
- Measure paired TPOT and mean accepted tokens per cycle across short (1K) and long (100K) contexts; reject if acceptance drops enough that $\Delta \text{TPOT} \ge 0$.

## Pitfalls
- Applying this technique under approximate/tolerance-based verification where draft logits leak into accepted tokens.
- Quantizing small launch-bound draft backbone layers (little bandwidth saved, high content-local acceptance volatility) instead of the byte-bound shared vocabulary head.
- Forecasting row-slicing savings linearly from bytes/row without measuring whether the underlying GEMM kernel is weight-streaming-flat for small $M$.

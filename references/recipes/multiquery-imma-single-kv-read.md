---
id: multiquery-imma-single-kv-read
op: attention.decode
technique: multi-query-imma-single-kv-pass
bottleneck: memory-bandwidth
hardware: NVIDIA GPU (CUDA sm_80-sm_120 with Tensor Core IMMA)
regime: speculative tree verification (M > 1 queries per sequence sharing a long quantized KV prefix)
verdict: WIN
effect: Amortizes quantized KV DRAM reads across all M verification queries in a single pass, keeping M-query attention latency near ~1x of single-query KV read time instead of scaling linearly with M.
model-scope: dense GQA decoder, hybrid linear-attention + full-attention decoder
preconditions: M > 1 query tokens attend to the same cached quantized KV prefix; hardware supports async global-to-SMEM copies (cp.async) and integer/FP Tensor Core MMA
failure-modes: Unswizzled SMEM layouts cause bank conflicts during MMA fragment loads; insufficient split-K parallelism under-utilizes SMs at small batch sizes; misapplying tree-attention causal masks corrupts speculative acceptance
---

## Hardware & Mathematical Mechanism
In speculative decoding tree verification, $M > 1$ candidate tokens (e.g., $M = 4 \dots 64$) share an identical KV prefix of length $L_{\text{ctx}}$. A naive SIMT decode-attention kernel launched per query reads the entire KV cache $M$ times:
$$\text{Bytes}_{\text{naive}} = M \cdot 2 \cdot H_{\text{kv}} \cdot L_{\text{ctx}} \cdot D \cdot b_{\text{kv}}$$
Because decode attention is strictly DRAM-bandwidth bound, naive per-query evaluation scales latency linearly as $O(M)$.

By staging each quantized KV tile once into shared memory and computing the $M \times N_{\text{tile}}$ score matrix $Q K^\top$ simultaneously via Tensor Core `IMMA` (or shared-CTA split-K with 1 warp per query row), DRAM traffic drops by up to $M\times$:
$$\text{Bytes}_{\text{fused}} \approx 1 \cdot 2 \cdot H_{\text{kv}} \cdot L_{\text{ctx}} \cdot D \cdot b_{\text{kv}}$$
Arithmetic intensity increases by $M\times$, turning $M$ memory-bound vector-matrix products into a single cache-streaming matrix-matrix multiply that executes near the single-query bandwidth floor.

## Actionable Rule
1. Stage quantized K/V blocks once per KV-head tile into XOR-swizzled SMEM via 16-byte asynchronous copies (`cp.async.ca.16`), double-buffering across KV sequence chunks.
2. Pack all $M$ query vectors (plus GQA head group where applicable) into the MMA $M$-dimension and evaluate $Q K^\top$ and $P V$ on Tensor Core `IMMA` with per-block dequantization scales applied in FP32 accumulators.
3. Apply the speculative tree bitmask directly to the score tile in registers prior to online softmax (`m_i, l_i` updates) and use split-K across the KV sequence dimension to saturate SMs at $B=1$.

## Verification & Falsifier
- Measure kernel duration in `nsys`/`ncu` for $M=1$ vs $M \in \{4, 8, 16, 32\}$ at fixed $L_{\text{ctx}}$; confirm $t(M) \approx 1.0\text{--}1.2 \times t(1)$ and DRAM bytes read stay flat (`~1x`).
- Verify zero SMEM bank conflicts in `ncu` (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared`) and check `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`) plus FP64 numerical parity under arbitrary tree masks.

## Pitfalls
- Skipping XOR swizzling on SMEM K/V tiles triggers 4-way to 8-way shared-memory bank conflicts on `ldmatrix` / fragment loads, throttling Tensor Core issue rate.
- Tree verification requires arbitrary ancestor masks, not a simple triangular causal mask; forgetting to mask non-ancestor draft tokens silently invalidates speculative verification.
- When $M$ is smaller than the MMA tile height (e.g., $M=4$ vs `m16`), pad or pack GQA heads into the $M$-dimension to avoid wasting Tensor Core lanes. Conversely, in high-GQA hybrid decoders (`rep = H_q / H_kv = 16`, `D = 128`), a single decode token ($M = 1$) already fills all `16` rows of `IMMA.16832.S8` with `0` wasted lanes, escaping the `5.75×` SIMT compute wall (`DRAM = 19.7%, fp32_fma = 25.1%` on `sm_89` `256K K5V4`) where widening SIMT `R_CAP` past `4` or adding SMEM `BAR.SYNC` regresses `-32%..-41%`.

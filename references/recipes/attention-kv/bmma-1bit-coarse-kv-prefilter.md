---
id: bmma-1bit-coarse-kv-prefilter
op: attention.decode
technique: 1bit-bmma-coarse-kv-prefilter
bottleneck: memory-bandwidth
hardware: NVIDIA sm_75..sm_120 (Turing through Blackwell, binary MMA `BMMA.168256.XOR.POPC`)
regime: long-context autoregressive decode at context length >= 16K-64K tokens
verdict: CONDITIONAL
effect: A 1-bit binary MMA coarse KV pre-filter (`BMMA.168256.XOR.POPC`, $p \cdot q = 1 < 8$) scans all KV blocks at 1-bit DRAM bandwidth before exact 5-bit `K5V5` scoring on top-K survivors, cutting long-context KV memory traffic with 0% retrieval quality loss when sparsity holds.
model-scope: long-context dense GQA / MHA autoregressive decoders
preconditions: context length >= 16K-64K where KV cache read dominates decode step latency; attention score mass is concentrated in a top-K subset of KV blocks; GPU supports 1-bit `BMMA.168256.XOR.POPC`
failure-modes: uniform or high-entropy attention distributions where surviving block fraction approaches 100%; short contexts (< 8K) where coarse pass launch and top-K selection overhead outweighs DRAM savings
---

## Hardware & Mathematical Mechanism

At context lengths $\ge 16\text{K}\text{--}64\text{K}$, single-token decode attention is strictly DRAM-bandwidth-bound on reading the historical KV cache. Storing a companion 1-bit sign plane $S_K = \text{sign}(K)$ alongside the exact quantized cache (e.g., 5-bit `K5V5`) reduces the coarse-pass key read volume by $5\times$ relative to 5-bit keys ($16\times$ relative to FP16):

$$\text{Bytes}_{\text{2-stage}} = \text{Bytes}_{1\text{b}}(K) + f_{\text{surv}} \cdot \text{Bytes}_{\text{exact}}(K, V), \quad f_{\text{surv}} = \frac{K_{\text{top}}}{N_{\text{blocks}}}$$

Because `BMMA.168256.XOR.POPC` evaluates 256-bit binary dot products per instruction via XNOR/XOR + popcount ($p \cdot q = 1 < 8$ operand bits per element), coarse Hamming-distance scoring achieves extreme compute throughput and low memory traffic. For signed query $q$ and key $k$, the Hamming similarity correlates monotonically with cosine similarity, letting a small surviving fraction $f_{\text{surv}}$ capture the dominant softmax mass before exact `K5V5` dot-product and value accumulation executes.

## Actionable Rule

1. Maintain bit-packed 1-bit sign planes of $K$ aligned to KV block boundaries alongside the exact `K5V5` KV cache (appended incrementally during prefill and decode).
2. During decode at context $\ge 16\text{K}$, run a coarse pre-filter pass using `BMMA.168256.XOR.POPC` over all KV blocks to produce block-level similarity upper bounds.
3. Select the top-$K$ surviving blocks (plus mandatory sink and local-window blocks) and execute exact `K5V5` attention only over those survivors.

## Verification & Falsifier

- Profile with `ncu` and `cuobjdump` (`sass-inspect`): confirm `BMMA.168256.XOR.POPC` is emitted with `0 B` stack (e.g., `REG:86 STACK:0` on `sm_89`), total DRAM bytes read (`dram__bytes_read.sum`) drops proportionally to $(1/b_{\text{exact}} + f_{\text{surv}})$, and net decode attention latency improves over full-cache exact `K5V5` at 16K and 64K context.
- **Boundary contrast (`p * q < 8` vs multi-bit GEMM):** On `sm_89`, `BMMA.168256.XOR.POPC` wins cleanly on 1-bit KV coarse screening (`p * q = 1 < 8`), whereas applying bitplane `BMMA` to 2-bit/multi-bit GEMM (`k_pack_x_2b` overhead `32.58 us`) **lost `-2.3%`** against native `IMMA.16832` (`64.79 TOPS` vs `66.31 TOPS` pair-row) — confirming that `BMMA` should stay strictly in the $p \cdot q < 8$ regime (1-bit coarse KV / `W1A1` / opt-in `W1A4`).
- Validate accuracy on 16K/64K needle-in-a-haystack retrieval and greedy token parity against exact `K5V5` (target 0% quality degradation).
- Falsifier: if required $f_{\text{surv}}$ for 0% retrieval loss exceeds the bandwidth break-even threshold (including coarse-pass read + top-K selection overhead), disable pre-filtering for that head or layer.

## Pitfalls

- Omitting initial attention-sink tokens or the local sliding window from mandatory survivors causes catastrophic perplexity spikes even when coarse Hamming correlation is high.
- Launching coarse pre-filter + top-K + exact pass as three separate high-overhead launches at short context (< 8K) regresses latency compared to a single fused exact KV scan.
- Neglecting sign-plane quantization bias when $K$ channels have strong non-zero per-channel mean; center or rotate $K$ before extracting the 1-bit sign plane if needed.

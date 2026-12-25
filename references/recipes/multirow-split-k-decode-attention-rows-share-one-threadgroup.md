---
id: multirow-split-k-decode-attention-rows-share-one-threadgroup
op: attention.decode
technique: threadgroup-row-colocation
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (dual-die, 80-core, 96 GB)
regime: exact speculative verify decode (B=1, L=3 query rows, 24 Q / 8 KV heads, head_dim=128, BF16 KV, 128 split-K blocks, 10K-100K context)
verdict: WIN
effect: Co-locating all L=3 query rows of a (KV head, key block) into one threadgroup of GQA*L=9 simdgroups eliminates cross-core/cross-die K/V re-streaming, cutting 100K full-attention latency from 10.35 ms to 5.31 ms (2.99x -> 1.53x memory read floor) and improving paired 100K TPOT by 14.0-14.6% with bit-identical outputs.
model-scope: dense GQA decoder with multi-query speculative verification
preconditions: baseline split-K decode kernel launches one threadgroup per (KV head, query row, key block); all L rows read identical K/V key ranges within each block; measured union-byte throughput * L approximates raw DRAM read floor (re-streaming signature); GQA * L simdgroups fit inside one threadgroup
failure-modes: merging all L rows into a single simdgroup to load K/V into registers once loses 3x simdgroup parallelism and serializes per-key online softmax, running 37% slower (7.36 vs 5.37 ms); sliding-window attention shifts start keys per row so address overlap disappears (-3.4%); short contexts already fit in cache (+0.2%); changing split-K block count alters reduction order and breaks bit-identity
---

## Hardware & Mathematical Mechanism
During exact speculative verification of $L$ query rows against a shared KV cache of length $S$ (e.g., $S = 102{,}419$ keys, `419.5 MB` of BF16 `K+V` per full-attention visit), a naive split-K decode kernel schedules one threadgroup per `(kv_head, row, key_block)`. On multi-core / dual-die GPUs, threadgroups for rows $0, \dots, L-1$ of the same `(kv_head, key_block)` execute on different shader cores or different dies, so the shared system cache fails to deduplicate their reads.

**Bandwidth re-streaming signature:**
$$BW_{\text{effective\_union}} = \frac{\text{bytes}_{\text{union}}(K, V)}{t_{\text{attn}}}, \qquad L \cdot BW_{\text{effective\_union}} \approx BW_{\text{read\_floor}}$$
Measured across 8 chained 100K full-attention visits (`read floor = 3.47 ms` at `968 GB/s`):
- **Separate threadgroups per row:** `10.35 ms` (`2.99x` read floor). Effective union rate `324 GB/s`, and `324 * 3 = 973 GB/s ≈ 968 GB/s`—proving every row streamed the full `419.5 MB` from DRAM independently.
- **Co-located threadgroup (`(32, GQA*L, 1) = 9` simdgroups):** Each simdgroup still executes the identical code over the identical key range and reduction order (preserving 100% bit-identity and unchanged Pass-2), but all $L$ rows hit the same core's L1/L2 cache: latency drops `10.35 -> 5.31 ms` (`1.53x` floor; 10K: `0.945 -> 0.771 ms`), cutting paired 100K TPOT from `17.44 -> 14.89 ms` (`+14.61%`, end-to-end 100K TPOT `-14.0%..-14.4%`).
- **Single-simdgroup register-merged anti-pattern:** Loading `K, V` once into registers and looping over all $L$ rows inside one simdgroup was exact but **37% slower** (`7.36 vs 5.37 ms`) because reducing active simdgroups by $3\times$ exposes the serial per-key online-softmax dependency chain. This also proves the residual `1.53x` over the memory floor is arithmetic/reduction latency, not DRAM bandwidth (varying keys-in-flight `TK in {2,4,8}` shifted latency by $\le 4\%$).

## Actionable Rule
1. Measure the same-layout KV read floor first; if `union_byte_rate * L ≈ read_floor`, rows are re-streaming `K/V` across cores/dies.
2. Co-locate all $L$ rows belonging to the same `(kv_head, key_block)` inside a single threadgroup with `GQA * L` independent simdgroups, keeping per-simdgroup inner loops, split-K block count, and Pass-2 reduction unchanged.
3. Do not collapse the $L$ rows into a single simdgroup when simdgroup count is needed to hide serial online-softmax math latency.
4. Attack any remaining `~1.5x` gap over the memory read floor via faster SIMD reduction/transpose math rather than further load sharing.

## Verification & Falsifier
- Verify bit-exact equality (`0` ULP diff) against single-row / separate-threadgroup decode attention on real 10K and 100K KV caches and across full speculative verify cycles.
- Compare achieved union-byte throughput against the raw read floor on the target GPU; skip if a single-die GPU's shared L2 already keeps the incumbent within `~1.2x` of the read floor or on sliding-window / short-context regimes.

## Pitfalls
- Applying row co-location to sliding-window attention where row $r$ attends to a shifted key window (`-3.4%` only at 100K due to low address overlap).
- Assuming CUDA CTA register-sharing designs (one warp/CTA owning multiple query accumulators) automatically win on architectures with deeper per-key softmax latency and smaller per-simdgroup register files.

---
id: chunked-prefill-bf16-tiling-breaks-bit-exactness
op: attention.prefill
technique: split-k-dispatch-pinning-for-chunked-prefill
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M1-M5)
regime: BF16 prefill, B=1, K=2 chunks ([1024, rest]) over ~2K-token prompts
verdict: CONDITIONAL
effect: Unpinned K=2 chunked prefill triggers split-K GEMM on narrow K/V projections (2-ULP layer-0 diff amplifying to 88-93% differing elements by layers 20-41 and 0.625-0.75 logit max-abs); padding K/V inputs past the split-K threshold (M>=1025) restores 100% bitwise equality across all 42 KV layers and logits at ~2% cost
model-scope: dense GQA decoder
preconditions: deterministic unchunked baseline; identical RoPE offsets, residual/norm order, and identical LM-head M across full vs chunked arms; K/V inputs padded past the backend split-K M threshold
failure-modes: misdiagnosing a shape-keyed split-K dispatch switch as irreducible BF16 rounding or model-quality failure; forgetting to match LM-head M across comparison arms; relying on device-class-dependent split-K thresholds without re-checking on wider GPUs or runtime updates
---

## Hardware & Mathematical Mechanism

Floating-point addition in BF16 is non-associative. When chunked prefill shrinks `M` (sequence chunk length), a GEMM dispatcher can cross a heuristic boundary from a regular single-reduction kernel to a **split-K** kernel that partitions `K` across threadgroups and accumulates partial sums in a different order.

On unified-memory GPUs with `16x16` tile grids, a typical split-K dispatch rule fires when:

$$\lceil M / 16 \rceil \cdot \lceil N / 16 \rceil \le T_{\text{mn}} \quad \text{and} \quad K \ge \max(M, N)$$

where $T_{\text{mn}} = 1024$ on base device tiers and $2048$ on wider device tiers.

For narrow GQA projections (`N = 256, K = 2048`):
- Full prefill (`M = 2029`) gives $\lceil 2029/16 \rceil \cdot 16 = 2032 > 1024$, selecting the regular kernel.
- Chunked prefill (`M = 1024` and `M = 1005`) gives $\le 1024$, sending both chunks to split-K.
- Per-op isolation on identical rows proves `q_proj`, MLP projections, RoPE, RMSNorm, and SDPA are bit-identical; only `k_proj` (`0.058%` of elements, `2 ULP`) and `v_proj` (`0.055%`, `2 ULP`) diverge.
- Downstream non-linearities amplify that `2-ULP` seed rapidly: `64 ULP` after RoPE/attention keys, `~29,680 ULP` at layer-0 output, `93%` of elements differing by layer 20, and `88%` by layer 41 (`0.625-0.75` logit max-abs, though greedy top-1 often survives).

The same shape-keyed reduction-order sensitivity applies to query re-blocking in full attention (e.g., capping attention mask size at `2^31` stays bit-identical at `S in {6144, 10240, 51200}` but shifts ULPs at `S = 98304` when the block count changes).

## Actionable Rule

1. Validate determinism first: two identical full-sequence prefills must be bit-exact in KV caches and logits.
2. Localize before theorizing: run each projection, norm, RoPE, and attention op on identical input rows while sweeping `M` across the suspected boundary (e.g. `512..2048`); a sharp step (e.g. at `M = 1025`) proves a dispatch threshold rather than gradual tiling drift.
3. If bit-exact chunked prefill is required, pad narrow K/V projection inputs up to `M_min` (`1025` for `N=256, T_mn=1024`) and slice the output back, pinning every chunk to the non-split-K reduction order.
4. Keep the final LM-head projection shape identical (e.g., `M = 1` last-token slice) across full and chunked arms.

## Verification & Falsifier

- Compare all layer KV tensors and final logits bitwise (`0` differing bits across all layers) between full prefill and padded chunked prefill.
- Measure the padding latency tax on the target hardware (typically `~2%` end-to-end when applied only to narrow `k_proj`/`v_proj`); falsify the pin if padding overhead exceeds the chunking win or if a wider GPU class has a larger $T_{\text{mn}}$.

## Pitfalls

- Comparing a full-`T` LM head (`M = 2029`) against a chunked LM head (`M = 1005`) reintroduces a GEMM shape mismatch at the final layer and hides an otherwise bit-exact trunk.
- $T_{\text{mn}}$ varies by GPU core-count class (`1024` vs `2048`) and kernel library version; verify the exact threshold on every target SKU.
- Neither a `1-2 ULP` KV mismatch alone proves quality degradation, nor does passing a numeric top-1 gate guarantee zero semantic wording drift in unconstrained decoding.

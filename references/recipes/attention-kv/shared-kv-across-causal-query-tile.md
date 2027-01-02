---
id: shared-kv-across-causal-query-tile
op: attention.prefill
technique: causal-query-tile-kv-sharing-split-cta
bottleneck: memory-bandwidth
hardware: NVIDIA sm_89 (Ada, 24 GB)
regime: batch-1 causal full-attention prefill (M=8 query tile, GQA 24:4, head_dim=256, row-scaled FP8 E4M3 KV, 8K-128K context)
verdict: WIN
effect: Grouping Q=4 adjacent causal queries per split CTA loads each E4M3 K/V element once (114 regs, 37,152 B SMEM, 0 spills) with 100% bitwise exactness, speeding the operator 1.40-1.50x (8K-64K) and cutting full-model TTFT by -12.33% (32K), -22.0% (64K), and -30.92% (128K, 1345.9->929.7 s) at unchanged 21,861 MiB peak VRAM
model-scope: dense GQA decoder with causal query tiles and row-scaled low-byte KV cache
preconditions: adjacent queries in the tile share the exact same split span and split begin; each query's causal end is known at launch; K/V cache is read-only during attention; grouped per-query FP32 online-softmax states fit registers and SMEM with 0 spills; runtime path actually dispatches to the tiled entry
failure-modes: grouping queries with different split begins (alters token-to-warp ownership and reduction order); pre-merging E4M3 K/V values with row scales (shifts multiplication rounding); exceeding register or static SMEM limits with oversized Q groups; expecting short L2-resident caches to scale as strongly as HBM-resident 64K-128K contexts
---

## Hardware & Mathematical Mechanism

An independent-query split-CTA attention kernel rereads the entire K/V span once per query, multiplying HBM bandwidth traffic by the query tile height $M$. For an $M = 8$ aligned query tile with `split_count = 16`, all eight consecutive queries share the exact same $\lceil \text{valid\_len} / 16 \rceil$ span and therefore identical **split begin** offsets; only each query's final causal end differs.

Grouping $Q \in \{2, 4\}$ adjacent queries into one split CTA iterates over the union of their K/V intervals, reads each raw FP8 E4M3 K/V element **once** from HBM, and updates $Q$ independent per-query FP32 online-softmax accumulators behind an active causal mask.

Four strict invariants guarantee **bitwise-exact** parity with independent-query execution:
1. Preserve every query's exact split begin/end and token-to-warp assignment.
2. Keep raw E4M3 K/V bytes and row scale factors separate until the exact original multiply expression (pre-scaling K/V alters rounding).
3. Preserve each query's exact FP32 dot product, running max, softmax sum, output accumulator, warp merge, cross-CTA merge, and BF16 cast order.
4. Emit partials into the identical `(query, head, split)` buffer layout so the downstream cross-CTA reduction kernel remains completely unchanged.

| Grouping on `sm_89` (`head_dim=256`) | Registers / Thread | Static SMEM | Stack / Spills | Operator Speedup (`8K / 32K / 64K`) |
| --- | ---: | ---: | ---: | --- |
| `Q = 2` | `74` | `18,576 B` | `0 B / 0` | superseded by `Q = 4` |
| **`Q = 4`** | **`114`** | **`37,152 B`** | **`0 B / 0`** | **`1.473x / 1.504x / 1.396x`** |

End-to-end model TTFT scaling (`21,861 MiB` peak VRAM unchanged, 100% identical output token IDs):
- `32K`: `177.82 -> 155.90 s` (**`-12.33%`**)
- `64K` (early / middle / late): **`-22.03% / -21.97% / -22.06%`**
- `128K` (middle): `1345.88 -> 929.71 s` (**`-30.92%`**)

## Actionable Rule

1. Trace the live prefill dispatch path first to confirm prompt chunks actually reach the tiled multi-query attention entry (not a single-query fallback loop).
2. Prove mathematically from launch positions and split count that all grouped queries share identical split-begin indices; keep an independent-query fallback for unaligned tails.
3. Compile `Q = 2` and `Q = 4` and audit resource usage (`0 B` stack/local spills, SMEM within SM cap) before GPU benchmarking; deploy only the single dominant group size (`Q = 4`) once it wins every admitted length bucket.

## Verification & Falsifier

- Run `cuobjdump --dump-resource-usage` to assert `0 B` stack frame and `0` spill loads/stores.
- Verify **bitwise equality** across every FP32 split partial, final attention output, KV cache bytes, and full-model generated token IDs before and after timing.
- Confirm full-model TTFT reduction at `32K-128K`; falsify if operator wins do not translate to model TTFT (e.g. L2-resident short contexts or non-attention bottlenecks).

## Pitfalls

- Grouping queries across a split-begin boundary silently shifts token-to-warp reduction order and breaks bitwise parity.
- Switching from scalar/SIMT FP32 online-softmax arithmetic to Tensor Core matrix-multiply accumulation is a separate non-bit-exact optimization requiring its own numerical tolerance gate.

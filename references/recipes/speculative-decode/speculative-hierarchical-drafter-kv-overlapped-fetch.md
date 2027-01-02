# `speculative-hierarchical-drafter-kv-overlapped-fetch`

- **Op:** `decode.speculative-draft`
- **Bottleneck:** `memory-capacity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Bounding a drafter to a 2K sliding window caps KV memory (`0.31` vs `40 GiB` at `256K`) yet loses `15–43%` acceptance on long-range tasks; scoring 64-token far pages at the target's middle layer and fetching top-$B$ unrotated KV pages from host DRAM overlapped with the second half of verification recovers up to `2.6×` speedup losslessly.

## Mechanism & Math
Full-attention drafters blow up VRAM and step time at long context (`40 GiB` drafter KV for `8 × 256K` requests, `2.22×` slower draft steps), forcing drafters onto fixed sliding windows (`2K`, `0.31 GiB`). However, once needed facts leave the `2K` window, draft acceptance drops `15–43%` at `256K`.

A two-tier hierarchical drafter KV eliminates both penalties without retraining:
1. **Middle-Layer Target Page Scoring:** During target verification, collect the queries of the last $Q$ committed tokens at a **middle** full-attention layer (costing zero acceptance vs final layer) and sum attention mass per 64-token page $s_b = \sum_{q \in Q} \sum_{j \in b} a_{q,j}$.
2. **Overlapped PCIe Fetch of Unrotated KV:** Unselected drafter KV pages live in host DRAM; GPU holds only a fixed paged pool (`far_budget + local_window`). While the target finishes the **second half** of its verification layers, a side stream scans page scores and asynchronously DMA-fetches the top-scoring missing pages into GPU pool slots, updating only the per-request page table (zero KV compaction copies).
3. **Position-Free RoPE Caching:** Store drafter keys in host/GPU **pre-RoPE** and apply slot-index rotary embeddings inside the attention kernel (`0..B-1`), keeping all relative distances within the drafter's trained range even when selected pages originate 200K tokens back.

## Actionable Rule
1. Store long-context drafter KV pages (`64` tokens/page) unrotated in pinned host DRAM, keeping only `local_window + far_budget` (e.g., `2K` total) in GPU HBM.
2. Score page importance at the target's middle attention layer and launch non-blocking `cudaMemcpyAsync(H2D)` on a side stream overlapped with the remaining `50%` of target verification layers.
3. Apply contiguous slot-based RoPE inside the drafter attention kernel so selected far pages require zero buffer copies or re-rotation.

## Verification & Falsifier
- **Evidence:** Restores long-context acceptance across block-diffusion, Markov-head, and MTP drafters up to `256K`, decoding up to `2.6×` faster than sliding-window drafters and `45%` faster than full-attention drafters at `256K` (`2.2×` higher concurrency).
- **Falsifier:** Verify `nsys` side-stream `H2D` fetch completes before target verification ends (`T_fetch <= 0.5 * T_verify`); if PCIe x8 stalls exceed `0.5 * T_verify` at tiny batch `B=1`, shrink `far_budget` or page count fetched per step.

## Pitfalls
- Scoring pages at the final target layer serializes page selection and host DMA *after* verification finishes, exposing full PCIe latency before drafting can start.
- Caching post-RoPE keys forces expensive inverse-rotation + re-rotation or exposes out-of-distribution relative distances when far pages are packed into a `2K` window.

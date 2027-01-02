# `sparse-kv-adaptive-cache-price-bonus-and-directory-payload-split`

- **Op:** `kv-cache`
- **Bottleneck:** `io-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** In tiered sparse-attention KV caches (`VRAM LRU <-> Host RAM / NVMe`), adding a dual-variable adaptive cache price bonus `delta = (bonus_base + price[l]) * max(mean(logits), 0.1f)` strictly to VRAM-resident pages at lookahead layer `L-k` raises cache hit rate from `85.8%` to `96.4%` (`-75%` SSD/PCIe miss bytes) while retaining `99.58%` attention mass; decoupling LRU directory reservation from DMA payload completion lets layer `L` rescore resident pages on Tensor Cores concurrently with in-flight page fills.

## Mechanism & Math
1. **Why Unbiased Top-K Page Selection Thrashes Offloaded KV Caches:**
   - Selecting top-`K` KV pages purely by raw attention score treats a `1 µs` VRAM hit and a `200 µs` NVMe/PCIe miss as equal cost. Marginal tail pages that flip across adjacent decode steps cause a steady `~14%` miss storm (`2,042` misses/layer/step at `bs = 28, topk = 512`), saturating PCIe/NVMe even when `>99%` of softmax mass already sits in VRAM.
   - A **fixed** residency bonus helps modestly (`85.8% -> 88.9%` hit), because optimal bias shifts with batch size, prompt entropy, and layer sharpness.
2. **Dual-Variable Adaptive Residency Price (`update_price`):**
   - At lookahead selection (`L-k`, e.g. `k = 3`), add a scale-normalized residency bonus **only** to pages already present in the VRAM LRU directory:
     $$\text{score}'_j = \text{score}_j + \mathbb{I}[\text{resident}(j)] \cdot (\text{bonus}_{\text{base}} + \text{price}_l) \cdot \max(\overline{\text{score}}, 0.1)$$
   - After resolving misses (before writeback flushes), update the per-layer shadow price against the per-step I/O budget $B = \min(b_{\text{req}} \cdot \text{bs}, \text{IO\_DEPTH} - 1)$:
     $$\text{price}_l \leftarrow \max\!\left(0,\; \text{price}_l + \frac{\text{misses}_l - B}{\text{topk} \cdot \text{bs}}\right)$$
   - When misses exceed the I/O budget, `price[l]` rises automatically until misses match hardware bandwidth; when queries shift to a genuinely novel span, high-logit pages easily overpower the bonus and pull into VRAM.
3. **Directory-vs-Payload Split, SMEM Deduplication & Tail-Flush Elision:**
   - **SMEM Top-K Deduplication:** Before touching the global LRU structure, deduplicate repeated page IDs per request inside a `2 * topk` shared-memory linear-probing hash table (`atomicCAS` + `atomicMin(&first[cell], t)`), preserving exact output reference indices (`refs[row][rank]`) while issuing only one LRU lookup per unique page.
   - **Directory-Ahead-of-Payload Overlap:** Reserve evicted/free LRU slots and update the residency directory (`LruView`) **before** the async DMA transfer finishes writing page payload bytes. Because rescoring (`score_resident` via FP8/INT8 Tensor Cores) reads only the compressed index keys + `LruView` (never payload KV), rescoring at layer `L` overlaps directly with in-flight DMA fills into the reserved slots.
   - **Completed Tail Page Writeback:** Append newly generated tokens to a partial tail slot; when `len % page_tokens == 0`, enqueue the completed page directly for async flush without issuing a bogus read from backing storage.

## Actionable Rule
1. **Never couple sparse KV page eviction/fetch to an unbudgeted raw Top-K selector over PCIe/NVMe:** add per-layer adaptive dual-variable pricing (`update_price`) bounded to the measured PCIe/NVMe `misses_budget` per step, and gate quality on `>= 99.5%` retained attention mass (plus 2-turn logit parity).
2. **Decouple LRU metadata updates from payload DMA completion:** update `LruView` immediately upon scheduling `L-k` prefetch so layer-`L` index rescoring and mask kernels run concurrently with payload H2D/NVMe fills; synchronize with `cudaStreamWaitEvent` strictly before the attention payload consumer.
3. **Deduplicate per-row sparse page IDs in SMEM (`2 * topk` hash table) before global LRU access** and count only true prefetch misses (excluding tail flushes) in the adaptive price controller.

## Verification & Falsifier
- **Controlled Simulation on 10 Sparse-Attention Layers (`cache = 640 pages/req`, `topk = 512`, `budget = min(16 * bs, 1023)`):**

| Batch `bs` | Policy | Hit Rate | Misses / Layer / Step | 10L SSD MiB/Step (`K5V5`) | 10L SSD MiB/Step (`FP8`) | Attention Mass Recall |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 16 | `bonus = 0` | `85.78%` | `1,164.8` | `31.28` | `45.50` | `100.00%` |
| 16 | `fixed = 0.15` | `88.91%` | `908.7` | `24.40` | `35.49` | `99.94%` |
| **16** | **`adaptive_price`** | **`96.41%`** | **`294.4`** | **`7.91`** | `11.50` | **`99.58%`** |
| 28 | `bonus = 0` | `85.76%` | `2,041.7` | `54.83` | `79.75` | `100.00%` |
| 28 | `fixed = 0.15` | `88.92%` | `1,587.9` | `42.64` | `62.03` | `99.94%` |
| **28** | **`adaptive_price`** | **`96.41%`** | **`514.3`** | **`13.81`** | `20.09` | **`99.58%`** |
| 56 | `bonus = 0` | `85.75%` | `4,086.4` | `109.74` | `159.62` | `100.00%` |
| **56** | **`adaptive_price`** | **`96.42%`** | **`1,027.9`** | **`27.60`** | `40.15` | **`99.58%`** |

- **Abrupt Topic-Shift + 32-Needle Stress Test (`2,048` pages, `cache = 640`, `topk = 512`, `budget = 16`, shift at step 30 with `+4.0` to `+5.5` needle spike vs `+3.2` new topic):**
  - At `+4.0` needle boost: `Raw Top-K` `pre=98.2%`, `shift5=73.9%`, `post=93.3%`, `needle_step0=96.9%`; **`adaptive_price (0.05–0.15)`** lifts transition hit to **`79.9%–80.1%`** and post-shift hit to **`99.6%`** while achieving **`100.0%` `needle_step0` recall** (`price` peaks at `0.88–0.92` during the shift, then decays back to `0.15–0.17`).
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`) NCU Proof — SMEM `2*topk` Linear-Probing Deduplication (`bs = 28, topk = 512`, `0` parity errors):**
  - `k_smem_dedup`: **`6.75 us`** (`57.3K` insts, `45.3%` L1 hit, `0 B` stack) — negligible compared to millisecond-scale attention/DMA.
- **Falsifier:** Measure real-context long-document attention mass recall and needle-in-a-haystack retrieval accuracy while logging `price[l]` trajectory. Cap `price[l] <= price_max` so sudden weak-logit (`< +2.0`) cold needles are never suppressed; if `price[l]` pegs at `price_max` without stabilizing or attention mass recall drops below `99.0%`, the VRAM LRU pool is undersized for the active working set (increase VRAM slots or shrink `bs`, do not raise `price_max`).

## Pitfalls
- Including tail-page writebacks in `d->count` passed to `update_price` falsely inflates `price[l]` and suppresses legitimate cold-page fetches.
- Using `cooperative_groups::this_grid().sync()` inside the LRU deduplication/planner kernel without launching via `cudaLaunchCooperativeKernel` (and verifying `bs <= maxActiveBlocksPerSM * numSMs`) deadlocks on oversubscribed batches.
- Failing to keep the index-key projection (`K`) frozen when fine-tuning a lookahead (`L-k`) query projection invalidates stored compressed index keys and breaks directory-to-attention alignment.

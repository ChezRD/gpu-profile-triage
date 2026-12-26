# `moe-speculative-expert-budgeting-cache-aware-pruning-and-skew-entropy`

- **Op:** `moe.offload`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Auxiliary-loss-free MoE load balancing flattens global corpus skew (causing static hot-expert lists to drop near random `~64%` while session-local decaying VRAM caches still hit `94–98%`), and under weak skew an $M$-token speculative verify window explodes unique active experts as $\mathbb{E}[U(M)] \approx E(1-(1-k/E)^M)$ — requiring adaptive `draft_len = 1`, cache-aware draft-tree pruning (lossless), or KL-gated verification expert budgeting (`MoE-Spec`/`CoPrune`).

## Mechanism & Math
1. **Why modern MoEs show weak global skew yet strong local cacheability:**
   - Architectures trained with **auxiliary-loss-free load balancing** (dynamic per-expert bias added before Top-$k$) deliberately drive **corpus-wide** expert usage toward uniform entropy (cold half still takes `~41%` of picks), destroying offline static hot-expert pinning (`~64%` hit rate vs `61%` random).
   - However, **within a single session or agent turn**, token routing retains strong temporal and group locality (*MoE-Infinity*, *HOBBIT*). Replacing pure static pinning or non-decaying LFU (which traps stale historical experts) with a **static-seeded + exponentially decaying-heat VRAM cache** (blending recency and decayed frequency) adapts within `1–2` turns to **`94–98%` hit rate**.
2. **Expert-union explosion under speculative verification:**
   - For $E$ routed experts with top-$k$ per token and expert probabilities $p_i$, verifying $M$ candidate tokens activates expected unique experts:
     $$\mathbb{E}[U(M)] = \sum_{i=1}^{E}\bigl(1 - (1 - p_i)^M\bigr) \xrightarrow{\text{uniform}} E\Bigl(1 - \bigl(1 - \tfrac{k}{E}\bigr)^M\Bigr)$$
   - When $p_i$ is flat (weak skew) and experts are offloaded, expanding draft width from $M=1$ to $M=6..8$ wakes up to `~4×` more cold experts per verify step, driving offloaded speedup to `~0%`.
3. **Lossless vs. lossy mitigations (2025–2026 taxonomy):**
   - **Lossless — Adaptive draft width $K(\text{residency})$:** Keep `draft_len = 1` on weak-skew offloaded MoEs (`+17%` decode vs `~0%` for wide drafts), cap strong-skew offload at `depth <= 2`, and enable wide `6–16`-token draft windows only when active experts are `~100%` VRAM-resident.
   - **Lossless — Cache-aware draft tree pruning:** Score draft tree branches before target verification and prune low-probability candidate nodes whose predicted experts miss the VRAM cache; target verification over the surviving tree remains **100% exact** (zero distribution drift).
   - **Lossless — Lookahead speculative prefetch (*SpecMoEOff*, *SP-MoE*, *MoE-SpeQ*):** Predict next-layer or next-step experts from draft/hidden states and issue asynchronous H2D prefetch only when compute overlap hides PCIe transfer time (otherwise execute cold `B=1` misses on the CPU lane).
   - **Lossy (KL-gated!) — Verification expert budgeting (*MoE-Spec*, *LuckySpec CoPrune*) & dynamic cold precision (*HOBBIT*):** Cap verified experts per layer at budget $B$ by summing router probabilities across the draft window and dropping tail cold experts (or loading lower-bit cold replicas). Decouples speculation depth from DRAM/PCIe traffic, **but modifies target logits** — requires strict 2,000-token KL and 2-turn parity validation.

## Actionable Rule
1. **Simulate before choosing a cache policy:** Run `gpu_diag.py route-sim <router_trace.jsonl> --fraction <vram_frac>` to compare `static` vs `lru` vs `heat` (decaying) vs `belady` (oracle ceiling); if `static` trails `heat`/`lru` by `>10 pp`, switch to a live decaying-heat VRAM cache (never ship a static-only hot list).
2. **Default to lossless speculation controls under offload:** Start with `draft_len = 1` on weak-skew offload; add cache-aware candidate-tree pruning or async lookahead prefetch before ever increasing draft window width.
3. **Gate any lossy budgeting or cold-precision downgrade:** Only adopt *MoE-Spec*/*CoPrune* expert budgeting or *HOBBIT* lower-bit cold replicas if `2,000`-token KL and `2`-turn agent replay pass target accuracy thresholds.

## Verification & Falsifier
- **Evidence (exact `E = 128, k = 8` analytical union sweep + empirical offload runs):**
  - **Exact unique-expert union curve $\mathbb{E}[U(M)]$ (`E = 128, k = 8`):**
    - *Weak aux-loss-free skew (`Zipf 0.25`, cold half = `41.0%` of picks):* `M = 1`: `8.0 (1.00×)` -> `M = 2`: `15.5 (1.93×)` -> `M = 4`: `28.9 (3.61×)` -> `M = 6`: `40.6 (5.08×)` -> **`M = 8`: `50.9 (6.36×)`** unique active experts per verify step!
    - *Strong Zipf skew (`1.1`, cold half = `9.9%`):* `M = 1`: `7.2` -> `M = 2`: `11.8 (1.47×)` -> `M = 4`: `19.2 (2.40×)` -> `M = 8`: `30.5 (3.81×)` (almost `2×` lower cold-union inflation than weak skew).
  - **Empirical MoE offload sweeps:** Static profiles stall at `~64%` (`61%` random) vs `94–98%` for live decaying VRAM cache, and `draft_len = 1` achieves `+17%` where wide `6–8`-token drafts drop to `~0%`; *MoE-Spec* (2026) and *LuckySpec* (2026) show bounding per-layer active experts during verification recovers scaling when wide draft trees saturate memory bandwidth.
- **Falsifier:** Measure unique cold experts per verify step $U_{\text{cold}}(M)$, `route-sim` hit gap (`heat - static`), and end-to-end `tok/s` across `M ∈ {1, 2, 4, 8}`. If $U_{\text{cold}}(M) \cdot T_{\text{miss}}$ grows faster than $\mathbb{E}[\text{accept}(M)]$, clamp $M$ or prune cold-missing draft branches; if lossy expert budgeting raises `2K` KL above tolerance, reject it.

## Pitfalls
- Benchmarking router cache policies or draft width on a single `30`-token cold prompt hides both the `1–2`-turn warm-up of live decaying caches and multi-turn topic shifts; always evaluate across multi-turn traces (see [moe-offload-mtp-union-and-layer-cache-allocation.md](moe-offload-mtp-union-and-layer-cache-allocation.md) and [cpu-moe-offload-ccx-numa-thread-sweep-and-dimm-thermal-trap.md](cpu-moe-offload-ccx-numa-thread-sweep-and-dimm-thermal-trap.md)).
- Pure LFU without exponential decay locks in experts from earlier prompts and underperforms LRU/decaying-heat on multi-topic agent sessions.

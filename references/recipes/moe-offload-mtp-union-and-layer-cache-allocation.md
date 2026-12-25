# `moe-offload-mtp-union-and-layer-cache-allocation`

- **Op:** `moe.offload`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Non-uniform per-layer expert cache sizing, router-skew-gated live decaying VRAM caches (`94–98%` hits on weak-skew MoEs where static profiles stall at `~64%`), phase switching at $N_\ell^* = \lfloor K_\ell^{(0)} / k_\ell \rfloor$, and matching speculative draft width to VRAM residency (`draft_len = 1` on weak-skew offload vs full windows only when `100%` VRAM-resident) prevent offloaded MoE decode stalls.

## Mechanism & Math
MoE routing skew is neither uniform across layers nor static across domains: specific layers exhibit persistent coverage troughs (`7.6–12.1 pp` lower hit rate under equal per-layer quotas), and top-6 expert overlap across domains averages only `0.184` Jaccard.

Four invariants stabilize an offloaded MoE cache ring:
1. **Measure router skew first (Static Profile vs Live Decaying VRAM Cache):** On **strong-skew MoEs** (e.g., top-100 experts cover `~70%` of activations), workload-matched static hot-expert profiles outperform stock lists (`36 -> 42 tok/s`). On **weak-skew MoEs** (where the cold half of experts still absorbs `~41%` of picks), a static hot-expert list stalls at `~64%` hit rate (barely above random `61%`). Combining static seeding with a **live exponentially decaying-heat VRAM cache** (decaying LFU/LRU recency so stale historical experts are evicted on topic/turn shifts) reaches **`94–98%` hit rate within `1–2` agent turns**.
2. **Non-uniform capacity & history-aware eviction:** Allocate per-layer slots $K_\ell$ proportional to layer miss sensitivity, and update residency using both activation recency and router score history (disabling history-aware replacement drops exact hit rates from `>90%` to `60–82%`, regressing TPOT `+30%`).
3. **Phase-switching threshold $N_\ell^*$:** For layer $\ell$ with resident slots $K_\ell^{(0)}$ and top-$k_\ell$ routing, when prefill batch tokens $N \ge N_\ell^* = \lfloor K_\ell^{(0)} / k_\ell \rfloor$, selective caching saturates toward full-layer union; switch prefill to alternating **two-buffer layer-wise H2D staging** ($T_\ell^{\text{steady}} \approx \max(T_\ell^{\text{compute}}, T_{\ell+1}^{\text{H2D}})$), keeping decode in selective per-expert caching (and execute cold `B=1` decode misses on the tuned CPU lane rather than synchronous PCIe — see [cpu-moe-offload-ccx-numa-thread-sweep-and-dimm-thermal-trap.md](cpu-moe-offload-ccx-numa-thread-sweep-and-dimm-thermal-trap.md)).
4. **Speculative draft width coupled to VRAM residency:** Speculative verification of $M$ draft tokens routes up to $\min(E, M \cdot k_\ell)$ unique experts per layer. Copying dense-model wide draft windows (`6–8` tokens) onto offloaded weak-skew MoEs wakes up to `4×` more cold experts per verify step, collapsing speedup to `~0%`; restricting offloaded weak-skew MoEs to `draft_len = 1` (`MTP len 1`) retains `+17%` decode speedup. Even on stronger-skew caches, `MTP depth = 2` amortizes resident weights (`23.1 -> 21.5 ms` TPOT) while `depth = 3` cuts acceptance (`78.3% -> 60.8%`) and regresses TPOT (`21.5 -> 22.3 ms`, `+3.7%`). Use wide parallel draft windows (`DFlash2` / multi-step trees) only when active experts are `~100%` VRAM-resident.

## Actionable Rule
1. Profile router skew (`cold-half share` and per-layer miss curve) before tuning offload: if the cold half receives `>25–30%` of picks, enable a **live decaying-heat VRAM expert cache** (never rely on a static hot-expert list alone) and size per-layer quotas $K_\ell$ by miss sensitivity.
2. Switch prefill layers with token count $N \ge \lfloor K_\ell^{(0)} / k_\ell \rfloor$ to ping-pong two-buffer full-layer H2D staging; keep decode in selective slot caching + 1-layer cross-layer prefetch (`max(0, T_overlap - tau_H2D) * BW_H2D / S_expert` cap).
3. Match speculative draft width to VRAM residency: use `draft_len = 1` on weak-skew offloaded MoEs, cap strong-skew offloaded MoEs at `depth <= 2`, and enable wide `6–16`-token draft windows only when expert miss rate approaches `0%`.

## Verification & Falsifier
- **Evidence:** Empirical sweeps show: (a) weak-skew MoE static hot-expert lists yield `~64%` hits (`~61%` random) vs `94–98%` with live decaying VRAM cache; (b) `30.0%` TPOT regression (`36.0 -> 46.8 ms`) without history-aware replacement; (c) on weak-skew offload, `MTP len = 1` delivers `+17%` while wide `6–8`-token drafts yield `~0%` (and on 40-layer strong-skew offload, optimal `depth = 2` hits `21.5 ms` vs `depth = 1` `23.1 ms` and `depth = 3` `22.3 ms`).
- **Falsifier:** Measure effective expert availability (`>= 94–99%`), cold misses per verify step, and TPOT across `draft_len ∈ {1, 2, 4, 8}`; if raising draft width grows cold-expert miss time faster than $\mathbb{E}[\text{accept}]$ grows, clamp `draft_len` down (to `1` on weak-skew offload).

## Pitfalls
- Approximate expert substitution (replacing a low-score near-boundary miss with a similar-score resident expert) removes demand H2D stalls (`92.4% -> 99.97%` availability) but is **lossy** (alters token distribution) and adds `+4.7%` CPU matching overhead at `B=1` if unbatched.

# `moe-offload-mtp-union-and-layer-cache-allocation`

- **Op:** `moe.offload`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Non-uniform per-layer expert cache sizing, routing-history-aware replacement, and phase switching at $N_\ell^* = \lfloor K_\ell^{(0)} / k_\ell \rfloor$ prevent offloaded MoE decode stalls, whereas pushing speculative MTP depth past `2` expands the active expert union and flips TPOT regressive (`21.5 -> 22.3 ms`).

## Mechanism & Math
MoE routing skew is neither uniform across layers nor static across domains: specific layers exhibit persistent coverage troughs (`7.6–12.1 pp` lower hit rate under equal per-layer quotas), and top-6 expert overlap across domains averages only `0.184` Jaccard.

Three invariants stabilize an offloaded MoE cache ring:
1. **Non-uniform capacity & history-aware eviction:** Allocate per-layer slots $K_\ell$ proportional to layer miss sensitivity, and update residency using both activation recency and router score history (disabling history-aware replacement drops exact hit rates from `>90%` to `60–82%`, regressing TPOT `+30%`).
2. **Phase-switching threshold $N_\ell^*$:** For layer $\ell$ with resident slots $K_\ell^{(0)}$ and top-$k_\ell$ routing, when prefill batch tokens $N \ge N_\ell^* = \lfloor K_\ell^{(0)} / k_\ell \rfloor$, selective caching saturates toward full-layer union; switch prefill to alternating **two-buffer layer-wise H2D staging** ($T_\ell^{\text{steady}} \approx \max(T_\ell^{\text{compute}}, T_{\ell+1}^{\text{H2D}})$), keeping decode in selective per-expert caching.
3. **Speculative expert-union penalty:** Speculative verification of $M$ draft tokens routes up to $\min(E, M \cdot k_\ell)$ unique experts per layer. While `MTP depth = 2` amortizes resident weights (`23.1 -> 21.5 ms` TPOT), increasing to `depth = 3` cuts token acceptance (`78.3% -> 60.8%`), increases speculative H2D expert transfers, and regresses TPOT (`21.5 -> 22.3 ms`, `+3.7%`).

## Actionable Rule
1. Replace uniform per-layer MoE cache quotas with miss-rate-weighted per-layer slot counts $K_\ell$, seeded from workload-domain profiles when available.
2. Switch prefill layers with token count $N \ge \lfloor K_\ell^{(0)} / k_\ell \rfloor$ to ping-pong two-buffer full-layer H2D staging; keep decode in selective slot caching + 1-layer cross-layer prefetch (`max(0, T_overlap - tau_H2D) * BW_H2D / S_expert` cap).
3. Cap speculative verification depth under MoE offloading at the knee where marginal acceptance gain exceeds marginal cold-expert H2D union cost (typically depth $\le 2$, never depth $\ge 3$ blindly).

## Verification & Falsifier
- **Evidence:** Empirical sweeps on 40-layer MoE show `30.0%` TPOT regression (`36.0 -> 46.8 ms`) without history-aware replacement, and optimal MTP depth `= 2` (`21.5 ms`) vs `depth = 1` (`23.1 ms`) and `depth = 3` (`22.3 ms`) due to acceptance drop (`95.2% -> 78.3% -> 60.8%`) and H2D union overhead.
- **Falsifier:** Measure effective expert availability (`>= 99%`) and per-depth TPOT; if raising speculative depth increases `cudaMemcpyAsync(H2D)` expert misses per round faster than $\mathbb{E}[\text{accept}]$ grows, clamp depth down by 1.

## Pitfalls
- Approximate expert substitution (replacing a low-score near-boundary miss with a similar-score resident expert) removes demand H2D stalls (`92.4% -> 99.97%` availability) but is **lossy** (alters token distribution) and adds `+4.7%` CPU matching overhead at `B=1` if unbatched.

---
id: prestage-across-the-guard-drain
op: e2e.pipeline
technique: pre-drain-host-work-hoisting-and-speculative-gather
bottleneck: host-sync
hardware: NVIDIA sm_100 (Blackwell)
regime: B=1 iterative diffusion/world-model rollout (10 steps/frame, dual captured graphs) gated by an unremovable D2H scalar predicate drain
verdict: WIN
effect: Hoisting input copies and speculative device-side table gathers ahead of a blocking D2H drain cut post-drain exposed host time 0.781 -> 0.331 ms/frame and frame latency -1.153% (27.048 -> 26.736 ms) with 0.0 rel-L2 drift, even as total launches/frame rose +34 (5630 -> 5664).
model-scope: diffusion transformer, any iterative GPU loop gated by a mandatory D2H predicate
preconditions: Loop body executes a blocking D2H scalar read that cannot be removed; prior in-flight GPU work (e.g., 2.5 ms graph replay) overlaps pre-drain host issue; pre-staged operands are not read by the alternate branch on miss
failure-modes: Pre-staging into a buffer read by the not-taken branch corrupts that branch; omitting host miss adjudication after a speculative device lookup silently serves row 0 on cache miss; evaluating speculative pre-staging in isolation without unconditional operand hoisting can read negative despite winning in composition
---

## Hardware & Mathematical Mechanism
When a hot GPU loop contains an unremovable blocking device-to-host (D2H) scalar read (synchronizing the stream to evaluate a safety/cache predicate), host launch cost is asymmetric across the synchronization boundary:
$$t_{\text{exposed}}(\text{op}) = \begin{cases} 0 & \text{issued BEFORE drain (hidden behind in-flight GPU work)} \\ t_{\text{host\_reentry}} + k \cdot t_{\text{standalone}} & \text{issued AFTER drain (GPU is strictly idle, } k \approx 2\text{--}4\text{)} \end{cases}$$

Measured on `sm_100` using low-overhead nanosecond CPU timestamps (`~0.5 us/frame`, since GPU events at `~9.5 us` each distort sub-20 us seams):

| Operation Issued Post-Drain | Exposed Post-Drain Host Time | Standalone Host Time | Multiplier |
|---|---:|---:|---:|
| Small eager device copy | 10.9 us | 6.5 us | 1.7x |
| First graph replay after drain | 22.8 us | 5.3 us | 4.3x |
| Subsequent graph replay | 16.5 us | 5.3 us | 3.1x |

The first kernel/graph issued after a blocking D2H wait carries a `~16-17 us` host wake/re-entry penalty that migrates to whichever op comes first post-drain. Moving work *across* the drain to the hidden side therefore cuts wall time even if total kernel launches increase:
- **Move A (unconditional operands):** Hoist graph-input buffer copies whose sources exist at loop entry to before the drain (`+0.783%`, `5/5` rounds).
- **Move B (speculative device-side index gather + fallback):** Replace a post-drain host-indexed row copy with a pre-drain device lookup (`argmax(keys == target)` + indexed gather) into the staged buffer, keeping exact host hit/miss adjudication after the drain to overwrite the buffer on miss.
- **Launch-count vs position ledger:** Deleted `9` launches/frame from the exposed post-drain window and added `43` launches/frame on the hidden pre-drain side -> **net `+34` launches/frame** (`5630 -> 5664`), yet exposed host time dropped `0.7811 -> 0.3310 ms/frame` and saturated frame time fell `27.0483 -> 26.7364 ms` (`-1.153%`).

**Non-additive composition:** Move B *alone* regressed `-0.259%` (adds `~5.4 us` device work replacing a `2 us` copy while leaving other post-drain ops ahead of the replay); stacked on top of Move A it gained `+0.373%` (`5/5` rounds) because Move A removed the intervening copies and let Move B eliminate an entire exposed launch slot.

## Actionable Rule
1. When a blocking D2H predicate cannot be deleted, audit every operation issued *after* the drain and classify its inputs: hoist all unconditional copies ahead of the drain (Move A).
2. For table/schedule copies seemingly gated by the host scalar, compute the lookup index and gather speculatively on device *before* the drain (Move B), preserving exact post-drain host adjudication and fallback overwrite on miss.
3. Benchmark all four factorial arms (`baseline`, `A`, `B`, `A+B`) round-blocked in a single process—never reject a pre-staging lever solely from its standalone arm.
4. Stop once the only remaining post-drain launch is the predicate-gated graph replay itself (`~22.8 us` of a `27.2 us` exposed window); reducing further requires altering the correctness contract.

## Verification & Falsifier
- Instrument seam timestamps with nanosecond host clocks (`perf_counter_ns`), not coarse GPU events, to verify post-drain exposed host time drops (`0.781 -> 0.331 ms/frame`).
- Verify Move B's fallback path by injecting a 100% forced-miss mode (`153/153` steps corrected) and asserting bitwise equality (`rel-L2 = 0.0`, `0` differing bytes over full rollout length) plus a positive-drift negative control.
- Confirm the alternate (miss/refill) branch never reads the pre-staged destination buffer prior to overwrite.

## Pitfalls
- Optimizing solely for lower kernel launch count misses that a hidden pre-drain launch costs only its device time (`~0` host wait), whereas an exposed post-drain launch adds `10-23 us` of idle GPU wall time.
- Omitting host hit/miss verification after a device `argmax` lookup silently maps missing keys to index `0`, producing silent numerical corruption instead of a fallback.

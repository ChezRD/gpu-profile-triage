# `megakernel-grid-barrier-cctl-ivall-vs-cuda-graph-conditionals`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** Megakernel software grid barriers (`red.release.gpu` + `ld.acquire.gpu`) emit `MEMBAR.ALL.GPU` + `CCTL.IVALL` (`~0.51–0.55 us`/barrier + L1 wipe on every phase, costing `~0.18 ms/cycle` at 340 phases), losing to CUDA Graph Conditional `SWITCH`/`WHILE` on static/bounded graphs unless split-barrier work-stealing hides asymmetric tail latency.

## Mechanism & Math
Comparing a single persistent cooperative megakernel (`1` launch with software grid barriers) against **CUDA Graph Conditional `WHILE`/`SWITCH`** (`CUDA 12.4+`):
1. **Hardware cost of grid barriers (verified on `sm_89` SASS):** Every `red.release.gpu` + `ld.acquire.gpu` grid barrier compiles on `sm_89` to `MEMBAR.ALL.GPU` + `ERRBAR` + `RED.E.ADD.STRONG.GPU` + `LDG.E.STRONG.GPU` + **`CCTL.IVALL`** (`0.51–0.55 us`/barrier empirically; flag-broadcast variants `0.61–0.94 us` are slower). Across `340` phases per decode cycle, pure barrier time is **`~0.17–0.19 ms`**. Worse, `CCTL.IVALL` **invalidates the entire L1 data cache** at every barrier, and out-of-line phase calls spill any cross-phase register state (`epoch`, `layer`, `ctl*`) to local memory — forcing L2/DRAM round-trips after every barrier (`~2.2–2.9 us` per step unless manually hoisted to `__shared__`).
2. **Resource union lock-in:** A persistent megakernel locks `100%` of phases to the **maximum** SMEM (`~98 KB`, capping `1 CTA/SM`) and maximum register footprint across all ops, whereas CUDA Graph Conditional `SWITCH`/`WHILE` executes independent kernels (`~0.6 us` HW launch boundary, `0` L1 wipe across non-barrier kernels, per-kernel register/SMEM caps allowing `2–8 CTAs/SM` on memory-bound norms/GEMVs).
3. **When megakernels WIN:** Only when **split barriers** (`k5_arrive` / `k5_wait`) let early-arriving CTAs steal asymmetric work (e.g. first `48` CTAs run GDN head state load + replay while straggler CTAs finish projections, saving `+0.75%–1.11%`) or per-chunk consumer counters replace full grid barriers (`+0.41%–0.59%`), OR when dynamic ragged routing cannot be expressed as bounded graph branches.

## Actionable Rule
1. **Default to CUDA Graph Conditional `WHILE`/`SWITCH`** (with `<= 2–3` bounded mega-graphs) for static or bounded-width topologies (`M in {1, 2, 4, 8}`, speculative verify/draft) so each kernel keeps its own optimal register/SMEM occupancy and avoids `CCTL.IVALL` per-phase L1 wipes.
2. **Use a persistent megakernel ONLY when** dynamic work-stealing / split barriers (`k5_arrive`/`k5_wait`) or fine-grained producer-consumer chunk counters eliminate cross-layer stalls that exceed `N_barriers * 0.55 us` + `CCTL.IVALL` reload overhead.
3. Inside any grid-barrier megakernel: pass kernel structs as `const __grid_constant__`, keep cross-phase loop indices/counters (`s_bar_k`, `s_mtp`) in `__shared__` (never spilled registers across `__noinline__` phase calls), and prefer Form-0 `red.release.gpu` + `ld.acquire.gpu` over two-word flag broadcasts.

## Verification & Falsifier
- Probe 4B SASS (`sm_89`): confirms `ld.acquire.gpu` emits `CCTL.IVALL` + `MEMBAR.ALL.GPU`.
- Inspect megakernel SASS (`cuobjdump`/`nvdisasm`): verify `STACK == 0` on `__grid_constant__` launch structs and zero `LDL`/`STL` on cross-phase loop counters.
- **Falsifier:** A/B benchmark megakernel vs CUDA Graph Conditional `SWITCH`/`WHILE` at pinned `2535 MHz`; if the megakernel's barrier stall (`smsp__stall_barrier` + `CCTL.IVALL` L2 miss traffic) exceeds CUDA Graph launch boundaries (`~0.6 us`/node), switch to Conditional Graphs.

## Pitfalls
- Trying to optimize a megakernel's grid barrier with a separate `go` flag word (`atom.acq_rel` + broadcast) adds a second cache line bounce and measures slower (`0.61–0.94 us` vs `0.51–0.55 us`).
- Enabling `cudaGraphNodeTypeConditional` (`SWITCH`) alongside cooperative multi-CTA grid launches or dynamic host-updated pointers that break graph topology invariants requires clean fallback to per-width replay.

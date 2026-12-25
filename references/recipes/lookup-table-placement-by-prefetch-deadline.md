# `lookup-table-placement-by-prefetch-deadline`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `memory-latency`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Token-indexed lookup tables (N-gram / per-layer embeddings) must be placed by each layer's compute prefetch window $W_\ell \approx 0.85\text{--}0.92(\ell/L)T_{\text{step}}$ under sequential contention $d_\ell = [s + T_\ell - W_\ell - d_{<\ell}]^+$: deep layers (`~9 ms`) hide uncached NVMe reads at `0%` stall, while shallow layers (`~0.3 ms`) demand DRAM/HBM or the dominant share (`f >= 0.5`) of a GPU row cache.

## Mechanism & Math
Massive conditional-memory N-gram tables (`50–200 GB`) depend **only on input token IDs**, so all row indices for a decode step are known at step start and can be prefetched asynchronously on a side stream while earlier layers execute. However, table layers experience vastly asymmetric prefetch windows $W_\ell \approx 0.85\text{--}0.92 (\ell / L) T_{\text{step}}$ (e.g., Layer 1 has `W_1 ~ 0.3 ms` vs Layer 14 `W_14 ~ 9.3 ms`, a `30×` difference).

Because I/O devices are shared across layers and lookups are issued sequentially at step start ($s$ = host cache-directory lookup time), exposed per-step stalls follow the coupled recurrence:
$$d_1 = [s + T_1 - W_1]^+, \qquad d_k = [s + T_k - W_k - d_{<k}]^+, \qquad \Delta = \sum_k d_k + \kappa$$
Even when a deep layer's reads fit its own window ($T_{14} \ll W_{14}$), its page reads contend on the shared disk/bus and inflate $T_1$ (`~1/8` per-page contention weight). Caching hot rows on the deep layer alone leaves the short-window shallow layer fully exposed (`+4.9%` vs `+6.4%` step overhead). Giving the shallow short-window layer $50\%\text{--}100\%$ of the GPU row cache ($f \ge 0.5$), issuing shallow-layer I/O first, deduplicating in-step page reads, and keeping the entire side-stream path inside the decode CUDA Graph (`host_fn -> H2D descriptors -> CUDA event`) cuts overhead by `~80%` (`+0.7–1.7%` total) while reclaiming `>175 GiB` of host RAM for KV cache.

## Actionable Rule
1. Probe per-layer prefetch windows $W_\ell$ empirically by injecting synthetic side-stream event delays at each layer inside the captured decode graph before deciding storage tiers.
2. Place deep-layer lookup tables ($W_\ell > T_{\text{NVMe}}$) uncached on local NVMe (`O_DIRECT` / `io_uring`) or over RDMA; keep zero-window (`layer 0`) or sub-millisecond (`layer 1`) tables in host DRAM/HBM or backed by a GPU row cache.
3. Allocate `>= 50%` (typically `50%–80%`) of any shared GPU row cache to the earliest short-window lookup layer, submit its I/O requests before deeper layers, and deduplicate 4 KiB page reads per batch step.

## Verification & Falsifier
- **Probe & empirical evidence:** Exposure model predicts injected multi-layer stalls to `0.12 ms` RMSE (`R^2 = 0.93` across `174` runs). Moving a deep layer (`W_14=9.3 ms`) to uncached NVMe adds `~0.0%` decode overhead; putting a `1M`-row GPU cache exclusively on Layer 14 yields `+4.9%` overhead vs **`+1.2%`** (`1` disk) / **`+0.7%`** (`4` disks) when split evenly (`f=0.5`), freeing `189 GiB` host memory (`223 -> 34 GiB`).
- **Falsifier:** Measure $\Delta_{\text{step}}$ with `nsys` event timestamps on main vs I/O side stream; if `event_ready(L_k) > layer_start(L_k)`, either raise $f_k$, add I/O threads/queues, or promote layer $k$ one memory tier up.

## Pitfalls
- Relying on static frequency lists for GPU row-cache admission: session traffic exhibits local reuse (`74–87%` LRU hit rate on agents vs `29–51%` static), so dynamic CLOCK/LRU admission is mandatory.
- Dropping N-gram hash heads to save bandwidth: head outputs are nearly orthogonal (`cosine ~ 0`), degrading N-gram contribution by `~35%`.
- Failing to keep host directory lookup + descriptor H2D inside CUDA Graph host nodes reintroduces host-sync launch bubbles.

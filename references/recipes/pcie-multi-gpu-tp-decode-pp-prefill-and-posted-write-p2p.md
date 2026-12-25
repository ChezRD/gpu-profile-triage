# `pcie-multi-gpu-tp-decode-pp-prefill-and-posted-write-p2p`

- **Op:** `multi-gpu.collective`
- **Bottleneck:** `interconnect-latency`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** On NVLink-less PCIe multi-GPU rigs, Tensor Parallelism (`TP=N`) wins bandwidth-bound decode (`+35%` to `+54%`) while Pipeline Parallelism (`TP=1`) wins long prefill (`2.0–2.5×`) by avoiding ~172 all-reduces per chunk; when running `TP>1`, direct posted-write 2-hop P2P under CUDA Graphs beats host-staged collectives up to `2.1×`, but requires a mandatory bidirectional startup write probe because IOMMU/ACS can make `cudaDeviceCanAccessPeer` lie and hang `__threadfence_system()`.

## Mechanism & Math
1. **Opposite parallelism winners for decode vs. long prefill over PCIe 3.0/4.0:**
   - **Decode (`M=1` or small speculative verify):** Latency is dominated by reading active weights from VRAM. Sharding weights across $N$ cards (`TP=N`) multiplies aggregate VRAM bandwidth by $N$, while tiny activation all-reduces (`2 × D × M` bytes) remain small enough to pay off.
   - **Long Prefill (`8K–32K` tokens):** Each layer requires 2 all-reduces (`~172` collectives per chunk across deep models, moving `~32.6 GB` across PCIe 3.0 at ~12–13 GB/s per hop) plus redundant $N\times$ dense/replicated work. Layer-pipeline (`TP=1`) keeps every cross-GPU hop linear once per stage boundary instead of all-reducing every layer.
2. **Direct posted-write 2-hop P2P vs. host-mapped bounce:**
   - Standard host-staged collectives bounce activations `GPU -> System RAM -> GPU`, halving effective PCIe bandwidth and adding host/sync jitter that breaks CUDA-graphed verify windows.
   - Direct GPU-initiated posted writes across PCIe (2-hop direct all-reduce inside CUDA Graphs) eliminate host staging latency and reclaim `1.45×` on speculative verify and `2.13×` on TP prefill.
3. **Why bare `cudaDeviceCanAccessPeer` is unsafe (IOMMU/ACS trap):**
   - PCIe Access Control Services (`ACS` with `ReqRedir`/`CmpltRedir`) and strict non-passthrough IOMMU translation intercept peer TLPs and route them through the CPU Root Complex.
   - The CUDA driver still reports `cudaDeviceCanAccessPeer == 1`, yet relaxed-ordering posted writes combined with `__threadfence_system()` flag polling either stall indefinitely (100% SM spin hang) or silently corrupt payloads.

## Actionable Rule
1. **Split parallelism by phase on PCIe-only multi-GPU rigs:** Benchmark `TP=N` vs. `TP=1` pipeline separately for decode and `8K–32K` prefill; use `TP=N` for decode/verify and layer-pipelining (`TP=1`) for long prefill whenever cross-bus collective volume exceeds stage-transfer cost.
2. **Gate direct posted-write P2P on a live bidirectional startup probe:** Never enable P2P collectives from `cudaDeviceCanAccessPeer` + `cudaDeviceEnablePeerAccess` alone. At initialization, verify **every directed GPU pair** with both `cudaMemcpyPeer` and a 1-thread direct posted-write kernel fenced with `__threadfence_system()`; automatically fall back to bit-exact host-mapped collectives if any pair fails or times out.
3. **Fix host PCIe fabric before tuning collectives:** On bare-metal Linux multi-GPU hosts, verify `nvidia-smi topo -m` / `topo -p2p`, enable IOMMU passthrough (`iommu=pt`), and disable PCIe ACS redirection in BIOS or via `pci=disable_acs_redir` when safe.

## Verification & Falsifier
- **Evidence:** On 4× PCIe 3.0 `sm_86` GPUs (`280B` MoE at `2.3 bpw`): `TP=4` beat `TP=1` pipeline on plain decode (`69.6` vs. `51.8 tok/s`, `1.35×`) and speculative decode (`96.7` vs. `62.9 tok/s`, `1.54×`), while `TP=1` beat `TP=4` on `8K` prefill (`3,816` vs. `1,939 tok/s`, `1.97×`) and `32K` prefill (`4,759` vs. `1,931 tok/s`, `2.46×`). Direct posted-write 2-hop P2P + CUDA-graphed decode beat host-staged bounce collectives on speculative verify (`96.7` vs. `66.8 tok/s`, `1.45×`) and `TP=4` prefill (`2,090` vs. `979 tok/s`, `2.13×`) with bit-exact fallback parity.
- **Falsifier:** Measure phase-separated decode and `32K` prefill throughput plus collective bus volume (`2 × L × 2 × B_tok × D × bytes`). If NVLink/SXM is present (or collective time `< 10%` of prefill step), `TP=N` can remain unified across both phases; if the bidirectional posted-write probe fails on any pair, force host-mapped collectives and verify zero hangs and bit-exact outputs.

## Pitfalls
- Benchmarking only `M=1` decode misses the `2.5×` `TP=4` prefill collapse, while benchmarking only `32K` prefill hides the `1.54×` `TP=4` speculative decode win.
- Ignoring per-card quantization block rounding (e.g., sharding 6 blocks across 4 GPUs allocates `2 × 4 = 8` blocks instead of 6) causes silent VRAM over-allocation and OOM during model load.

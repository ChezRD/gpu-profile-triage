# `moe-pcie-vs-cpu-reuse-threshold-and-kv-pin-clash`

- **Op:** `moe.offload`
- **Bottleneck:** `memory-capacity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** On PCIe Gen4 x8 consumer GPUs (`~12.5 GB/s`), streaming a cold MoE expert to GPU loses to fused CPU execution below break-even reuse $n^* \approx 6\text{--}10$ tokens (`B=1` decode), while statically pinning hot experts inside 16 GB VRAM collapses 128K decode `-10.6%` once KV cache squeezes free VRAM.

## Mechanism & Math
Two opposing bottlenecks govern offloaded MoE inference on a 16 GB consumer GPU (`PCIe Gen4 x8`, `~12.5 GB/s` pinned DMA):

1. **H2D Streaming vs. Fused CPU Execution Break-Even:** Transferring an expert of size $S_e$ bytes over PCIe costs $t_{\text{H2D}} = \tau_{\text{DMA}} + S_e / \beta_{\text{H2D}}$, while computing $n$ routed tokens on CPU costs $t_{\text{CPU}}(n) = a_{\text{CPU}} + b_{\text{CPU}} \cdot n$. Streaming to GPU only wins when token reuse $n$ exceeds:
 $$n^* = \frac{t_{\text{H2D}} + t_{\text{GPU}}(n) - a_{\text{CPU}}}{b_{\text{CPU}}}$$
 For `2.65–4.70 MB` 4-bit experts on PCIe Gen4 x8 (`t_H2D = 0.22–0.39 ms`, `a_CPU = 0.08–0.13 ms`, `b_CPU = 0.028 ms/tok`), $n^* \approx 5.7\text{--}9.7$ tokens. At `B=1` decode ($n=1 < n^*$), **copy-on-miss H2D is 1.7–2.4× slower** than computing cold experts in a single fused parallel CPU pass overlapped with resident GPU experts via pinned mapped flags. During prefill ($n \gg n^*$), H2D streaming wins cleanly.
2. **Static Expert Pinning vs. Long-Context KV Headroom:** On a `16 GB` GPU (`0.7 GB` driver + `2.6 GB` dense backbone), `128K` context with `Q8` KV takes `~5.4 GB` (`7.3 GB` for experts), whereas `256K` `Q8` KV takes `~10.8 GB` (leaving `< 2 GB`). Statically pinning experts sized for short-context headroom steals dynamic LRU/KV slots at `128K` where token routing diversifies, inducing cache thrash (`-10.6%` decode) that is immediately recovered (`+23.8%`) by capping max context / using `Q4` KV (`2.7 GB` @ `128K`) to restore expert cache capacity.

## Actionable Rule
1. In `B=1` decode (`n < n*`), keep hot experts GPU-resident (`LDG.E.EF` on streamed weights) and execute cold misses on a **CUDA-detached CPU worker pool** overlapped with GPU resident work using one layer-granular pinned-memory CP doorbell (`cuStreamWriteValue32` + `cuStreamWaitValue32` on `cudaHostAllocMapped` / `cuMemHostRegister`: `2.99–6.14 us/rt`, `0` SM threads, `0` CUDA calls on CPU MoE workers, `0.995x` IMMA; or `cuLaunchHostFunc_v2(CU_HOST_TASK_SPINWAIT)` + `futex_wake` at `18.64 us/rt`, `0.3%` idle CPU when CPU workers sleep — [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](../pipeline-autonomy/cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)) rather than per-expert demand H2D copies or `cudaStreamSynchronize`.
2. In prefill (`n >= n*`), sort experts by token count $n_e$, stream high-reuse experts (`n_e >= n*`) through double-buffered GPU staging slabs, and route tail experts (`n_e < n*`) to CPU until $\max(T_{\text{CPU}}, T_{\text{PCIe}})$ balances.
3. Size static expert pinning **after** reserving worst-case target-context KV footprint (`MemoryGovernor`); never let pinned expert slabs starve KV or dynamic hot-expert cache at `128K+`.

## Verification & Falsifier
- **Probe & empirical evidence:** PCIe Gen4 x8 model gives $n^* = 5.7\text{--}9.7$ tokens (`2.65–4.70 MB` Q4 experts); `128K` Q4 KV leaves `10.0 GB` expert headroom vs `1.9 GB` at `256K` Q8 KV. Benchmarked `16 GB` MoE sweeps confirm static pinning gains `+26.3%` short-context decode while regressing `-10.6%` at `128K` until context/KV budget is bounded (`+23.8%` recovery).
- **Falsifier:** If `nsys` shows `cudaMemcpyAsync(H2D)` inside `B=1` decode for `n=1` cold experts without prefill reuse, or VRAM free headroom drops `< 10%` at target context length, switch cold `B=1` misses to overlapped CPU execution or shrink KV/pinned footprint.

## Pitfalls
- Applying copy-on-miss caching on PCIe Gen3/Gen4 x8 at `B=1` without measuring $n^*$: transfer latency dominates CPU dot-product cost.
- Using whole-layer granularity (`all-or-nothing` offload) instead of expert-granular placement wastes `~2×` VRAM coverage (`27%` vs `61%` GPU route hits at equal VRAM).

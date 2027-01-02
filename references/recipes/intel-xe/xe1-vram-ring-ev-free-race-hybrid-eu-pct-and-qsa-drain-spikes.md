---
id: xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes
op: moe.offload
technique: xe1-vram-staging-ring-ev-free-gate-hybrid-eu-quota-and-layer-drain-balance
bottleneck: io-bandwidth
hardware: Intel Arc / Xe1 (acm-g10 / DG2, 8 GiB VRAM, Level Zero immediate command lists)
regime: multi-bank VRAM staging rings overlapping hybrid host/EU prefetch across heterogeneous recurrent and attention MoE layers
verdict: WIN
effect: Reusing a 2-half VRAM staging-ring bank across layers without `AppendBarrier(ev_free)` + host sync silently corrupts `352/4,096` words under compute delay (`0/4,096` with `ev_free` gating); in hybrid host+EU staging-ring prefill, over-sizing the EU quota (`35%`) starves host threads (`335 ms` idle) and serializes `~80%` of EU jobs into post-layer `eu_drain`, whereas balancing `20-25%` EU quota (`6-8` copy WGs, 2-step lookahead) hides `68-71%` (`937-1,133 MiB`) inside compute (`1,721.6 -> 1,885.4 tok/s`, bit-exact); attention-only layers lacking a long fused kernel hit `<= 5.36 ms` `eu_drain` spikes.
model-scope: any multi-layer out-of-core MoE inference runtime using a VRAM staging ring on Intel Arc DG2
preconditions: runtime overlaps lookahead expert prefetch into a multi-bank VRAM staging ring across recurrent and attention layers using parallel host copy queues and intra-kernel EU prefetch
failure-modes: silent cross-layer weight corruption (`352/4,096` words) when layer `L+2` overwrites bank `0` before layer `L`'s consumer retires, `~200 ms` serialized `eu_drain` stalls when the EU transfer quota exceeds the fused compute window, and `5.36 ms/L` exposed drain spikes on attention-only layers
---

## Hardware & Mathematical Mechanism

Verified via a Level Zero `0xBAD0F00D` cross-layer poison harness (`DMESG_DELTA = 0`) and 40-layer hybrid recurrent/attention sparse MoE prefill (`~2.4K` tokens, `256` experts, `top-8`, `8 GiB` VRAM Arc A750, `15 GiB` host RAM, bit-exact greedy parity):

| VRAM Staging-Ring Hazard / Tuning Knob | Broken / Untuned Behavior | Verified Fix & Quantified Impact |
|---|---|---|
| Cross-layer bank reuse (`0xBAD0F00D` poison harness) | Overwriting bank `0` from copy queue without `ev_free` -> **`352 / 4,096` words corrupted** | Emit `AppendBarrier(ev_free[bank])` after consumer finishes + host `zeEventHostSynchronize(ev_free[bank])` before refill -> **`0 / 4,096` corrupted**, `0.0 ms` exposed wait |
| Hybrid host+EU quota (`35%` EU without fused recurrent) | `fused_drained = 17.6-19.8%` (`~80%` serialized into `~200 ms` `eu_drain`), host threads sit **`335.5 ms` idle** (`1,756 tok/s`) | Fuse recurrent scan + tune **`20-25%` EU quota (`6-8` copy WGs, 2-step lookahead)** -> **`68.0-70.7%` (`937-1,133 MiB`) hidden**, `40L` `1,241.6 -> 1,145.7 ms`, **`1,885.4 tok/s`** |
| Heterogeneous attention-only layers (`10 / 40` layers) | Attention layers lack a `2.64 ms` recurrent host kernel -> exposed `eu_drain` spikes up to **`5.357 ms/L`** | Fuse EU prefetch into attention, weight-decode, activation-quant, and conv kernels (`+123 ms` fused window across `40` layers) or scale down EU quota on attention layers |
| Relaxed / out-of-order compute command list (`RELAXED_ORDERING`) | `0%` inter-launch overlap AND collapses speculative drafter acceptance (`96.0% -> 1.5%`) | Keep strictly `in-order` immediate compute command lists (`AUDIT_XE_UNORDERED_CL` clean) |

1. **Mandatory Cross-Layer `ev_free` Bank-Lease Invariant:** In a 2-half VRAM staging ring (`half = layer & 1`), compute executes layer `L`'s MoE consumer on bank `0` while prefetch threads fill bank `1` for layer `L+1`. On layer `L+2`, host threads wrap back to bank `0` — if layer `L`'s consumer has not retired, the producer immediately overwrites live weights (`352 / 4,096` corrupted words in the `0xBAD0F00D` poison test). Recording `zeCommandListAppendBarrier(ccs, ev_free[half], 0, nullptr)` after every MoE consumer and synchronizing `ev_free[next_half]` before bank reuse eliminates cross-layer races with `0.0 ms` exposed stall (`free_w = 0.0 ms`).
2. **Quota Matching Across Heterogeneous Layers:** When host copy threads and intra-kernel EU copy WGs split a per-layer prefetch queue, assigning more bytes to the EU pool than the layer's fused compute window can drain forces a serialized post-layer `eu_drain` pass while host threads sit idle. Sizing the EU share per layer class (`~20-25%` on recurrent layers, lower on attention-only layers until attention/decode/conv kernels carry fused prefetch) eliminates `5.36 ms/L` drain spikes and pushes 40-layer prefill to `1,885.4 tok/s` (`71.7 ms` from `2,000 tok/s`).

## Actionable Rule

1. Gate every multi-bank VRAM staging ring across layer boundaries with a per-bank completion lease before overwriting that bank, and verify with a delayed-consumer `0xBAD0F00D` poison unit test. Where supported, replace `AppendBarrier(ev_free[bank])` + `zeEventHostSynchronize` with event-free monotonic sequence counters driven directly from hardware memory-sync ops (Command Streamer `zexWriteToMemory`/`WaitOnMemory` on Xe1; Driver API `cuStreamWriteValue32`/`WaitValue32` or top-level Graph `BatchMemOpNode` on CUDA — see [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](../pipeline-autonomy/cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)) so host prefetch threads require zero GPU runtime handles.
2. Balance hybrid host+EU staging-ring quotas (`~20-25%` EU, `6-8` head copy WGs, 2-step lookahead) so `fused_drained >= 65%` and host-worker idle stays minimal; tailor the EU share per layer type (recurrent vs attention) so attention layers avoid multi-millisecond `eu_drain` spikes.
3. Keep compute command lists strictly `in-order` (forbid `ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING` / `CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE` on DG2).

## Verification & Falsifier

- Run a delayed-consumer `0xBAD0F00D` cross-layer poison unit test on the staging ring (`0 / 4,096` corrupted words required).
- Inspect per-layer `eu_drain` max latency and `fused_drained %` alongside `gpu_diag.py xe-audit --src-dir <src>` (flags `AUDIT_XE_UNORDERED_CL` on relaxed/out-of-order command lists).
- **Falsifier:** If all layers have uniform compute duration and `fused_drained >= 90%`, raising the EU share above `25%` can further shorten transfer time as long as `eu_drain` max stays `< 0.5 ms/L`.

## Pitfalls

- Checking only intra-layer ring wrap instead of cross-layer `ev_free[bank]` passes short unit tests while silently corrupting weights under real multi-layer compute skew.
- Setting a single high global EU H2D share (e.g., `35%`) across a hybrid model hides the fact that 25% of layers (attention-only) lack a long fused host kernel and stall `> 5 ms/L` in `eu_drain`.

## Related Recipes

- [xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d](xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d.md)
- [xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock](xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock.md)
- [split-plane-moe-down-h2d-overlap-and-cross-layer-staging-ring-race](../moe-distributed/split-plane-moe-down-h2d-overlap-and-cross-layer-staging-ring-race.md)

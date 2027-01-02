---
id: prefill-bucket-graph-capture
op: e2e.pipeline
technique: fixed-bucket-gpu-graph-capture
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell), NVIDIA sm_89 (Ada), NVIDIA sm_120 (Blackwell 8 GB)
regime: prefill, batch=1, fixed prompt-length buckets or repeated execution envelopes
verdict: WIN
effect: Eliminates host kernel-launch overhead and post-prefill KV mirror copies, cutting B=1 T=64/128/256 prefill from 15.36/15.54/15.50 ms to 3.79/4.25/5.00 ms (~3-4x), short-admit concurrency-16 throughput +51.2% (3078.6 -> 4654.8 tok/s), and 64-layer 1K prefill TTFT -9.57% (amortizing capture after 6-8 requests).
model-scope: any
preconditions: Pointwise fusions are already applied (leaving host submission gaps around many small kernels), prompt lengths repeat or map cleanly to fixed buckets, KV/state/stream addresses are stable, and repeated requests amortize one-time capture latency and graph VRAM overhead.
failure-modes: Counting replay-only latency as a cold-request speedup when capture costs ~1 s; capturing a graph that writes into temporary KV buffers instead of directly into decode KV buffers (leaves mirror copy overhead); exploding VRAM by capturing too many distinct prompt-length buckets (+1,010 MiB for a 64-layer 1K graph).
---

## Hardware & Mathematical Mechanism
After fusing norm, add-norm, and RoPE kernels reduces GPU-busy time, short and medium prefills (`T = 64..1024`) still dispatch hundreds to thousands of small kernels per request. The wall-clock gap between total TTFT and GPU-busy time is dominated by host launch latency (`t_launch * N_kernels`) and inter-kernel scheduling bubbles.

Capturing an entire fixed-length prefill bucket into a static GPU command graph collapses hundreds of host submissions into a single graph replay and—when wired to write directly into the decoder's fixed KV/state buffers—eliminates post-prefill KV mirror copies:

| Regime & Hardware | Eager Prefill | Graph Replay | Net Effect |
| --- | --- | --- | --- |
| Dense `B=1`, `T=64/128/256` (`sm_100`) | `15.36 / 15.54 / 15.50 ms` | `3.79 / 4.25 / 5.00 ms` | `3.1–4.1x` faster |
| Serving admit `B=1, T=64` (`sm_100`, c=16) | `37.555 ms` admit (`3078.6 tok/s`) | `3.430 ms` admit (`4654.8 tok/s`) | `+51.2%` throughput |
| Hybrid `B=1`, `T=4k/8k` (`sm_120`) | baseline | `1.30x / 1.25x` | `20–23%` lower PP |
| 64-layer `1K` (`sm_89`) | `1.756 s` TTFT | `1.588 s` TTFT | `-9.57%` (`-0.168 s/req`) |

**Amortization & memory budget:**
Capture itself is expensive and allocates persistent graph/pool memory. For `N` requests hitting a bucket:
`N_breakeven = ceil(t_capture / (t_eager - t_replay))`
On the 64-layer `sm_89` 1K bucket, startup capture cost `0.948–1.156 s` and saved `0.146–0.168 s/req`, breaking even after **6–8 requests** (`5.64` observed in service) at a cost of **`+1,010 MiB` peak VRAM** (while keeping `3,807 MiB` free and decode TPOT unchanged within `+0.12%`).

## Actionable Rule
1. Profile wall-vs-GPU-busy ratio (`nsys`) after pointwise fusion; apply prefill bucket graph capture when host submission overhead dominates remaining prefill time.
2. Bind captured prefill graphs directly to the decoder's persistent KV/state buffer addresses so no post-prefill mirror copy is needed between prefill and decode.
3. Select a small discrete set of prompt-length buckets (e.g., `64, 128, 256, 1024`) sized to workload distribution and VRAM headroom; pre-capture buckets at service startup for resident workloads.
4. Keep an eager-execution switch for A/B verification and for out-of-bucket or one-off cold prompt lengths that cannot amortize `t_capture`.

## Verification & Falsifier
- **Host-gap check (`nsys`):** Confirm inter-kernel GPU idle gaps collapse during graph replay compared to eager execution.
- **Honest lifecycle reporting:** Measure and report three separate numbers: one-time capture time `t_capture`, steady-state replay median `t_replay`, break-even request count `N_breakeven`, and peak VRAM delta (`delta_VRAM`).
- **Bitwise/token parity:** Verify captured graph replay produces identical outputs (`100%` greedy parity / byte-identical records) to the eager path and zero decode-step regression.

## Pitfalls
- **Cold-request misrepresentation:** A one-shot CLI run pays `t_capture + t_replay` and will be *slower* than eager if `t_capture > t_eager - t_replay`; never claim replay-only numbers for cold uncached requests.
- **Unbounded bucket proliferation:** Capturing graphs lazily for arbitrary distinct sequence lengths exhausts VRAM quickly (`~1 GB` per large-model bucket).
- **Hidden KV copy:** Capturing into scratch KV buffers and copying into decode KV buffers after replay forfeits a large fraction of the prefill-to-decode handoff win.

---
id: ane-offload-marginal-trade-and-engine-contention
op: attention.whole-head
technique: heterogeneous-accelerator-offload
bottleneck: engine-contention
hardware: Apple Silicon unified-memory GPU + neural coprocessor (NPU, 16 GB unified memory)
regime: diffusion transformer, 512x512 (1152-token tile), 32 blocks, one resident FP16 NPU MLP program per block already active
verdict: ANTI
effect: Adding a second NPU program in the same dependency chain drops its rate to 0.55x standalone (1.88 -> 1.04 TMAC/s) and slows the untouched sibling NPU MLP program by 11.3%; offloading attention heads costs 3.46 ms/head on NPU while recovering only 1.1 ms/head on GPU-blocking legs (+11.1%/+20.8%/+373% per-step median at h=4/8/16), and 128 MiB/head residency across 32 blocks induces 3.18M swapouts at h=16.
model-scope: diffusion transformer and layered architectures with an existing resident NPU program per block
preconditions: per-arm memory swapouts and step variance recorded; timing aggregated over all GPU-blocking legs vs all NPU-blocking legs; standalone NPU probe uses the exact production operator graph rather than a simplified proxy
failure-modes: extrapolating standalone single-program NPU throughput into multi-program composition without a contention factor; crediting latency drop on one GPU wait leg when another blocking leg absorbs it; treating NPU wall-clock idle time as schedulable capacity behind a blocking host loop; sizing memory residency at small offload fractions instead of the sweep ceiling
---

## Hardware & Mathematical Mechanism

An offload from GPU to a co-resident neural coprocessor (NPU) reduces step latency only when, per unit of offloaded work:

$$\Delta t_{\text{GPU,recovered}} > \frac{W_{\text{moved}}}{R_{\text{NPU,standalone}} \times \eta_{\text{contention}}}$$

Four hardware effects break naive standalone projections:

1. **Multi-program NPU contention ($\eta_{\text{contention}} \approx 0.55$):** Adding a second NPU program in the same block dependency chain degraded its throughput from 1.88 to 1.04 TMAC/s and slowed the untouched sibling NPU MLP program by 11.3% (28.19 -> 28.45 -> 31.37 ms across 960 calls).
2. **Lossy GPU recovery and blocking-leg absorption:** Shedding arithmetic $A$ from the GPU recovers only $\sim\frac{2}{3}(A / R_{\text{GPU}})$ in wall time because part of the shed work overlapped other execution. Measuring a single GPU wait point overstated recovery by 2x (10.1 of 18.9 ms removed from one wait leg reappeared in a downstream attention wait leg; similarly 11.7 of 21.4 s in a contracted-axis value-projection split).
3. **Host-serial critical path and unreachable idle:** Blocking host NPU dispatch calls force $\text{makespan} = \max(t_{\text{GPU}}, t_{\text{NPU,host}})$. Once cumulative host-serial NPU time exceeds queued GPU work in that stage, further offload removes work from an already idle GPU. Even 68.8% wall-clock NPU idle time cannot be exploited when gaps fall outside the blocking host loop.
4. **Unified-memory residency ceiling and numerical re-entry:** Constant-weight NPU programs require persistent resident weights (128 MiB/head across 32 blocks -> 2 GiB at $h=16$, triggering 3.18M page swapouts and 4-5x slowdown on 16 GB unified memory). Numerically, FP16 offload error depends on where partials re-enter: a value-projection split feeds scaled dot-product attention without norm/residual dilution and amplifies trajectory error (PSNR 36.76 dB), whereas the same arithmetic on an output projection enters through a residual add (PSNR 51.09 dB).

| Offload shape (32-block diffusion transformer) | Effective NPU rate | Marginal / step outcome |
|---|---:|---|
| MLP columns (6656 / 12288 rows, sole NPU program) | 5.36 TMAC/s | -30.9% (WIN) |
| MLP by whole tokens | 3.55 TMAC/s | +4.0% (ANTI) |
| Output projection columns (8 heads, no overlap) | — | +8.6% (ANTI) |
| Whole attention heads ($h=4, 8$) | 1.04 TMAC/s (contended) | +11.1% / +20.8% (ANTI) |
| Value projection contracted-axis (2048 / 4096 cols) | net zero (-0.3%) | PSNR 36.76 dB parity fail (ANTI) |

| Per 960 block calls (ms) | $h=0$ | $h=4$ | $h=8$ | Marginal / head |
|---|---:|---:|---:|---:|
| Total GPU-blocking wait | 61.44 | 57.85 | 52.64 | -0.90, -1.30 |
| Total NPU dispatch + sibling | 28.19 | 42.05 | 55.85 | +3.47, +3.45 |

## Actionable Rule

- Keep at most one NPU program per transformer block, targeting high-arithmetic constant-weight projections (e.g., MLP column partitions) rather than activation-by-activation matmuls with long elementwise operator chains.
- Before tuning offload ratios, verify the host-serial gate ($\sum t_{\text{NPU,stage}} < t_{\text{GPU,queued}}$) and compute total resident weight memory at the maximum sweep point against physical unified memory headroom.
- Benchmark the exact production operator graph on the NPU (including all reshapes/elementwise ops; a 16-op proxy overstates a 57-op graph by 36%) alongside all already-resident NPU programs.
- Avoid FP16 partial-sum splits whose outputs enter softmax/SDPA directly without normalization or residual dilution.

## Verification & Falsifier

- Measure paired runs at three offload fractions ($h=0, h_1, h_2$), summing **all** GPU-blocking wait legs and **all** NPU dispatch legs (including untouched sibling programs). If the marginal ratio $\Delta t_{\text{GPU,total}} / \Delta t_{\text{NPU,total}} < 1$ and flat across points, falsify the offload immediately.
- Log OS page swapouts and unified-memory footprint at the maximum offload point; reject any configuration that elevates swapouts or degrades adjacent pipeline stages (text encoder / VAE).
- Verify bit-exact parity at $h=0$ and trajectory PSNR/rel-L2 parity at $h>0$.

## Pitfalls

- Weight volume is not the primary NPU rate limiter: activation-by-activation attention matmuls with 50+ cheap ops ran at 1.88 TMAC/s standalone vs 5.36 TMAC/s for constant-weight MLP at comparable weight bytes.
- Never quote end-to-end wall time without isolating adjacent stages that silently absorb unified-memory pressure.
- Never assume standalone NPU throughput survives multi-program composition on the same block.

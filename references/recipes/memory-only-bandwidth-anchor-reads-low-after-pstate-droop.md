---
id: memory-only-bandwidth-anchor-reads-low-after-pstate-droop
op: e2e.pipeline
technique: compute-keep-warm-before-bandwidth-anchor
bottleneck: measurement
hardware: Apple Silicon unified-memory GPU (M5 Ultra, 80-core GPU, 96 GB)
regime: roofline calibration anchors (sum / rowsum / copy over 4 GiB BF16) between host synchronizations
verdict: CONDITIONAL
effect: Unheated memory-only anchors read 350-550 GB/s (or 700.7 GB/s) due to GPU P-state droop, understating the true 1088.7 GB/s median (1110.0 GB/s max) sustained bandwidth measured once preceded by a short compute keep-warm.
model-scope: any
preconditions: GPU with dynamic performance-state (P-state) scaling that downclocks between short host-synchronized dispatches when measuring a brief (few-millisecond) memory-only kernel.
failure-modes: Computing a theoretical byte floor from a drooped bandwidth anchor inflates estimated hardware efficiency (making a slow workload look near-roofline); comparing anchors captured across mixed clock states invalidates roofline deltas.
---

## Hardware & Mathematical Mechanism
Roofline analysis bounds memory-bound execution time by `t_floor = bytes_moved / BW_anchor`. On GPUs with aggressive dynamic frequency/power management (such as Apple Silicon AGX P-states), a brief memory-only dispatch (`~3–10 ms` for a `4 GiB` reduction or copy) launched immediately after a host synchronization with no preceding GPU compute can execute before the clock controller ramps out of a low-power P-state.

Measured on an 80-core unified-memory GPU (`4 GiB` BF16 `sum` anchor):
- **Unheated isolated anchor:** `350–550 GB/s` (and `700.7 GB/s` in a warmer capture)—understating peak sustained bandwidth by `1.5–3.1x`.
- **With compute keep-warm** (two `4096 x 4096` BF16 GEMMs immediately preceding the anchor inside the same synchronization window): `1088.7 GB/s` median (`1110.0 GB/s` max), stable across 10 interleaved rounds.
- **Workload cross-check:** A production-shape `925 MB` dependent BF16 GEMV chain reached `1090.3 GB/s`, confirming the keep-warm anchor reflects true active-workload bandwidth while the unheated anchor reflects an idle-clock artifact.

## Actionable Rule
1. Precede every short memory-only bandwidth anchor (and any model-free streaming or dispatch micro-probe) with a brief compute keep-warm kernel (e.g., two `4096 x 4096` BF16 matmuls) inside the **same** synchronization window before timing the anchor.
2. Interleave anchor variants over `>= 10` rounds, record `min / median / max`, and state explicitly which statistic defines `BW_anchor`.
3. Measure anchors in the same process/session as the target workload and cross-check `BW_anchor` against a dependent GEMV chain matching production tensor footprints.

## Verification & Falsifier
- **Keep-warm differential check:** Measure the bandwidth anchor with and without the preceding compute matmul; if `BW_warm / BW_cold > 1.05`, P-state droop is active and cold anchors are invalid.
- **Production-chain sanity check:** Compare `BW_anchor` against a large cold-weight dependent GEMV ladder (`>= 512 MB–1 GB`); the two sustained bandwidths should agree within `~2–5%`.

## Pitfalls
- **False roofline saturation:** Dividing workload bytes by a drooped `550 GB/s` anchor reports `~95%` roofline utilization when the workload is actually running at `< 50%` of the hardware's `1090 GB/s` capability.
- **Cross-session clock drift:** Reusing an anchor measured in an earlier cold session against a thermally warm production run mixes distinct P-states and skews roofline ratios.
- **Long anchors exception:** Very long continuous anchors (hundreds of milliseconds) ramp clocks internally, but adding the inexpensive keep-warm eliminates transient ramp bias across all durations and chips.

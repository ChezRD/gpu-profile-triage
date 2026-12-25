---
id: measure-component-ceiling-before-optimizing
op: campaign.method
technique: reverse-amdahl-share-bounding-and-decomposition
bottleneck: measurement
hardware: GPU (architecture-agnostic)
regime: any optimization lever with a boundable theoretical maximum swept across a regime axis (sequence length, batch size, resolution)
verdict: CONDITIONAL
effect: Inverting end-to-end gain by a lever's theoretical maximum cheaply orders a regime axis and detects saturation plateaus, but misestimated true component share by 4.3x (12% backed-out vs 52.1% measured) when the lever shifted work from an asynchronously hidden leg onto a blocking critical leg
model-scope: any
preconditions: lever's theoretical maximum is independently boundable AND genuinely realizable on the critical path (removing work rather than relocating it across a synchronization boundary); gains are calibrated against an A/A noise floor
failure-modes: publishing a reverse-Amdahl back-out as a measured component share (4.3x-7.9x error on overlapped pipelines); dividing by a theoretical reduction when the lever moves work off an async-hidden leg onto a blocking leg; treating an uncalibrated or partial-block flat curve as a saturation plateau; equating a large gain at one length with optimization quality rather than large component share
---

## Hardware & Mathematical Mechanism

Reading Amdahl's Law backwards attempts to infer a component's wall-clock share $f_c$ from a measured end-to-end fractional speedup $g$ and the lever's theoretical fractional reduction $r_{\max}$ on that component:

$$\hat{f}_c \approx \frac{g}{r_{\max}}$$

When a lever purely deletes critical-path work, $\hat{f}_c$ bounds component share without running a profiler. **However, when a lever shifts work between concurrent execution engines, the realized reduction $r_{\text{real}} \ll r_{\max}$, causing catastrophic underestimation of $f_c$.**

Empirical falsification on a heterogeneous unified-memory GPU + NPU prefill pipeline (`T = 479..1856`, shifting `2720` MLP intermediate columns from GPU `5408 -> 2688` onto NPU `6880 -> 9600`; nominal critical-path potential $r_{\max} = 28.6\%$, or crude GPU-column halving $r_{\text{crude}} = 50.3\%$):

| Mean `T` | Tiles | Measured E2E Gain ($g$) | A/A Noise Floor | Back-out $\hat{f}_c$ (`r=28.6%`) | Disposition |
| ---: | ---: | ---: | ---: | ---: | --- |
| `479` | `4` | `+3.31%` | `0.77%` | `~12%` | stop / saturated |
| `837` | `7` | `+3.17%` | `0.37%` | `~11%` | plateau (`-0.14 pp`) |
| `1000` | `8` | `+4.80%` | `1.28%` | `~17%` | growing |
| `1388` | `11` | `+7.43%` (partial) | `0.40%` | `~26%` | marginal |
| `1856` | `15` | `+13.06%` | `0.48%` | `~46%` | keep |

Direct in-arm additive wall-clock decomposition (`+0.08%` instrumentation overhead) at `T ~ 480` refuted the `~12%` estimate:
- **True measured MLP wall share:** **`52.1%`** (`797.0 ms` total) — a **`4.3x` miss** (and `7.9x` miss against `6.6%` under `r = 50.3%`), far exceeding the `2x` denominator spread.
- **Physical cause:** Inside `797.0 ms` of MLP wall time, the NPU leg was `534.7 ms` (`67%`) and **blocking**, while the GPU leg was `262.3 ms` and already **hidden by asynchronous overlap**. Moving `2720` columns shortened the hidden leg and lengthened the blocking leg, so the lever could never approach `-28.6%`.
- **What survived:** Both the regime ordering (`short T < long T`) and the stop/plateau disposition (`tiles 4 -> 7` saturated) remained valid, for a deeper critical-path reason.

## Actionable Rule

1. Use reverse-Amdahl $\hat{f}_c = g / r_{\max}$ **only** as a zero-cost sort key and stop/continue filter across a regime axis — never report $\hat{f}_c$ as a measured component share.
2. Always state the exact denominator $r_{\max}$ AND explicitly list any work the lever *adds* to another engine or synchronization leg.
3. Verify whether removed work sits on the critical path or behind asynchronous overlap before dividing; follow any promising or paradoxical plateau with direct additive in-arm timing decomposition (`nsys` timeline or low-overhead stage timers).

## Verification & Falsifier

- Calibrate every point on the gain-vs-regime curve with an A/A noise floor (interleaved AB/BA blocks) before calling a flat segment a plateau.
- Validate any back-out share against direct additive wall-clock decomposition (`sum(stage_times) ~= wall_time`, hook cost `< 0.5%`); falsify the back-out model whenever `|f_measured - f_est|` exceeds denominator uncertainty.

## Pitfalls

- A method that yields the right decision ("stop tuning at short `T`") from a 4.3x-wrong number ("MLP is only 12%") creates dangerous false confidence in the wrong next target ("optimize the other 88%").
- A large end-to-end gain at one point (`+13.06%` at `T = 1856`) reflects component size as much as optimization quality; always compare across multiple regime points.

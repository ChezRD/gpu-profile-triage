# `bimodal-process-latching-and-telemetry-aliasing`

- **Op:** `campaign.method`
- **Bottleneck:** `measurement`
- **Backend:** `any`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** In-process repeats (`-r N`) mask process-latched bimodal GPU regimes (`0.37%` vs `22.6%` cross-process spread) while a naive mean (`117.0 tok/s`) reports a phantom valley (`104` vs `130`), and 2.0 s telemetry pollers over `<1 s` compute bursts alias onto idle/load gaps (`19-33 W` vs `77-288 W`) alongside false idle throttle flags and 2.4x multi-GPU pipeline power skew.

## Mechanism & Math
Two distinct consumer-GPU measurement traps invalidate performance and thermal conclusions:
1. **Process-Latched Bimodality & Mean-in-Valley Fallacy:** Drivers/GPUs can latch into one operating mode per OS process (page/NUMA placement, clock-hysteresis, or allocator segment state). Repeating $R$ runs *inside one process* measures within-mode repeatability ($\text{CV} < 0.3\%$), hiding `>10%` bimodal spread across independent OS processes—where arithmetic mean $\mu = \frac{1}{2}(\mu_1 + \mu_2)$ lies in an empty valley the GPU never occupies.
2. **Telemetry Sampling Aliasing, False Throttle Flags & Power-Cap Floors:** When compute duration (`~0.93 s` for `pp512+tg128`) is shorter than `smi` polling (`1–2 s`) and flanked by weight loading, pollers sample idle/load windows (`19–33 W` at `30–49 °C` vs true `77–288 W` at `57–83 °C`). Meanwhile, driver `THROTTLE_STATUS` bits can fire falsely at cold idle (`33 °C / 16 W`), firmware enforces hard `MIN_POWER_LIMIT` floors (`100 W` on `165 W` card; `210 W` on `300 W` card), pipeline/layer-split multi-GPU power skews `2.4×` toward the final card (`61 / 81 / 102 / 147 W`), and PSU OCP trips occur only during simultaneous multi-GPU large-chunk dense prefill + saturated CPU threads (never bandwidth-bound decode).

## Actionable Rule
1. Execute every benchmark as **1 measurement per fresh OS process** (`N >= 5` cold-spawned processes with thermal cooldown and pinned clocks); report both cluster medians whenever `spread >= 10%` and `max_sorted_gap / mean >= 5%`.
2. Require `T_compute >= 5 * T_poll` (`>= 10 s` sustained compute) for any power/thermal measurement, flag `< 40%` TDP power under valid throughput as **TELEMETRY UNRELIABLE**, gate throttling strictly on `(T_junc, T_mem, SCLK < pinned_SCLK)` rather than boolean driver flags, and record `(power_limit, min_power_limit)` in every run.

## Verification & Falsifier
- **Empirical probe:** Confirmed `power.min_limit = 100.00 W`; `129.41 ms` burst sampled at `2.0 s` read `28.59–32.75 W, 48–49 °C` vs `73.96–77.24 W, 61 °C` (`2.6×` power, `+12 °C`) on a `2480.77 ms` burst.
- **Empirical probe:** In-process `-r 5` gave `spread = 0.37%` (`130.0 tok/s`), while 10 separate processes gave `spread = 22.6%`, `mean = 117.04 tok/s` (valley), and clusters `104.12` vs `130.10 tok/s` (`21.9%` gap).
- **Falsifier:** Re-run single-process `< 1%` CV claims across 5 separate processes; compare `smi` peak power at `0.2 s` vs `10 s` compute windows.

## Pitfalls
- Accepting a `~10%` speedup when baseline and candidate latched opposite modes, or claiming an architecture "sips power" from a `< 1 s` benchmark polled every `2 s`.

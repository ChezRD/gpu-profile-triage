---
id: native-control-family-alarm-is-not-hardware-diagnosis
op: campaign.method
technique: multiple-testing-control-and-aa-calibration
bottleneck: measurement
hardware: Apple Silicon unified-memory GPU (16 GiB unified memory)
regime: microbenchmarking resident BF16 transformer blocks (T=1024/2304, text=128/512) under repeated A/A null controls
verdict: CONDITIONAL
effect: Two-sided alpha=0.05 per-panel testing yields ~10% per-panel and ~34.3% four-panel family-wise false-alarm rates; even randomized ABBA/BAAB with 8-direction Bonferroni alpha=0.00625 produced a p=0.00488 A/A alarm, proving A/A alarms invalidate calibration without diagnosing a hardware root cause
model-scope: any
preconditions: experimental protocol, sample count, and family-wise error rate are frozen before data collection; every trial (including failed A/A controls) is retained in the record
failure-modes: interpreting a statistically significant A/A contrast alone as proof of DVFS/thermal/cache hardware instability; retrying or pruning samples until a control passes; substituting earlier-cell timings for a missing cell; using a later calibration pass to retroactively rescue failed prior decisions
---

## Hardware & Mathematical Mechanism

When validating GPU benchmark harnesses via A/A (identical-callable) null controls, naive per-panel p-values severely understate the family-wise false-alarm probability:

- Testing both directions at $\alpha = 0.05$ yields an ideal per-panel alarm probability of $p_1 \approx 0.10$.
- Across $k = 4$ independent shape panels, the family-wise probability of observing at least one alarm purely by chance is:

$$P(\ge 1\text{ alarm}) = 1 - (1 - 0.10)^4 \approx 0.3439 \quad (\sim 34.4\%)$$

- Real GPU timing series are temporally autocorrelated (shared thermal trajectory, background OS tasks, boost-clock drift), inflating false alarms even beyond the i.i.d. binomial formula.

Empirical observation on resident BF16 transformer blocks (`T = 1024/2304`, `text = 128/512`):
- An `800`-call diagnostic across `20` panels triggered A/A alarms despite identical callables, early output release, and `20` warmup calls, with latencies co-moving across both arms.
- Even a stricter prospective protocol using randomized `ABBA/BAAB` four-call blocks and an 8-direction Bonferroni family threshold ($\alpha_{\text{fam}} = 0.05 / 8 = 0.00625$) still alarmed on `T=2304 / text=128` at $p = 0.0048828125$.
- Because schedule order and hardware state were confounded without hardware telemetry counters, the A/A alarm **invalidated that calibration** but did **not** identify whether DVFS, cache state, thermal throttling, or OS scheduling caused the drift.

## Actionable Rule

1. Freeze the full measurement protocol (shape matrix, warmup count, randomized `ABBA/BAAB` block schedule, and family-wise $\alpha$ across all panels and both directions) **before** collecting timing data.
2. Compute exact represented-time sign tests retaining ties rather than assuming Gaussian i.i.d. timing residuals.
3. Save 100% of samples including failed A/A controls; never retry-until-pass, delete outliers post-hoc, impute a missing cell from earlier cells, or retroactively rescue failed historical evaluations using a newer calibration.
4. Keep four claims strictly separate: (a) operator numerical correctness, (b) A/A timing control validity, (c) hardware root-cause attribution (requires direct clock/thermal/counter traces), and (d) end-to-end acceptance.

## Verification & Falsifier

- Verify that family-wise A/A calibration passes on all target cells with locked clocks/isolated host load before interpreting any A/B speedup smaller than the A/A noise floor.
- To diagnose actual hardware instability, pair timing traces with explicit GPU clock, temperature, power, and OS preemption (`ru_nivcsw`) counters; falsify any hardware diagnosis unsupported by direct counter correlation.

## Pitfalls

- Seeing `0` alarms on a single 8-block randomized run does not prove hardware stability if the run had different thermal/schedule state than the failing run.
- Running repeated A/A calibrations until one passes converts a `0.00625` Bonferroni gate into a guaranteed false-confidence p-hacking loop.

---
id: weight-only-w8-scoped-by-m-metal
op: gemm.projection
technique: m-scoped-weight-only-w8-quantization
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (14-core, 16 GiB unified memory)
regime: single-batch (B=1) decode (M=1) vs prefill (M=512), max context 2048, tied embeddings
verdict: WIN
effect: Scoping W8 weight-only quantization to M=1 (keeping BF16 at M>1) avoids +30.51% prefill TTFT regression while cutting decode 15.880->12.553 ms/tok (-20.94%), and including the tied lm_head cuts decode further to 11.324 ms/tok (88.31 tok/s) and peak memory 2607.4->2457.3 MB at 99.2% top-1 parity
model-scope: dense GQA decoder with tied embeddings
preconditions: M=1 decode is weight-bandwidth-bound (calibrated roofline confirms weights dominate per-token bytes); fused quantized GEMV kernel available; unified-memory headroom supports dual M-scoped weight copies if BF16 prefill is retained
failure-modes: applying W8 globally across prefill M=512 (+30.51% TTFT from dequant compute overhead); assuming W4 delivers its 3.56x byte cut (only 64-73% realized due to dequant ALU limits); excluding tied lm_head by intuition without measuring (forfeits 17.1% of remaining byte traffic and 150 MB peak); comparing cross-session B/A ratios when the baseline improved between sessions
---

## Hardware & Mathematical Mechanism

At `B = 1` decode (`M = 1`), linear projections stream the entire weight matrix for a single token (`t = bytes / BW_eff`). On a 14-core unified-memory GPU (`166.9-191.2 GB/s` calibrated memory roofline), BF16 decode moved `1265.5 MB/token` at `42.9%` roofline efficiency (`15.880 ms/tok`).

**1. Bandwidth realization ratio determines bit-width (W8 vs W4):**

| Weight Width | Byte Reduction vs BF16 | Measured Decode GEMV Speedup | Bandwidth Realization |
| --- | ---: | ---: | ---: |
| **W8** | `1.882x` | `1.59-1.93x` | **`85-103%`** (bandwidth-bound) |
| W4 | `3.556x` | `2.26-2.60x` | `64-73%` (dequant ALU-limited) |

W8 captures essentially its entire theoretical byte reduction, whereas W4 loses a third of its byte advantage to inline dequantization overhead.

**2. Regime scoping by `M` (`W8` for `M = 1`, `BF16` for `M > 1`):**
- Global W8 wins decode (`-20.41%`) but regresses prefill (`M = 512`) TTFT by **`+30.51%`** because compute-bound large-`M` GEMMs pay extra dequantization ALU cycles — cutting net end-to-end request gain to `-12.98%`.
- Dispatching W8 strictly at `M = 1` and BF16 at `M > 1` preserves the full decode win (`-18.76%..-20.94%`, `15.880 -> 12.553 ms/tok`), keeps TTFT within noise (`-6.5..+7.5 ms`), and yields `-18.51%` end-to-end at a residency cost of `+467.93 MB` for dual weights (`+115.61 MB` when replacing an already redundant BF16 copy).

**3. Never exclude `lm_head` by assumption:** Quantizing the tied `lm_head` / embedding table removed `145.86 MB/token` (`17.1%` of remaining per-token traffic), lowered peak memory by `150.04 MB` (`2607.37 -> 2457.33 MB`), sped decode from `12.553 -> 11.324 ms/tok` (`88.31 tok/s`), and *improved* accuracy parity (`99.2%` top-1, `100%` sequential `B = 4` parity).

**4. Exact byte accounting & workload-dependent exclusion:** At context `640`, 8-bit KV quantization touches only `36.70 MB/token` (`4.3%` of step traffic) — cleanly ruled out at short context, yet explicitly flagged to reopen at long context because KV bytes scale linearly with sequence length while weight bytes stay constant. Analytical memory predictions match hardware to the byte (e.g., removing a redundant `352.32 MB` BF16 gate/up copy freed `352,321,536` bytes; any discrepancy where peak saving exceeds weight bytes removed, e.g. `855 MB` vs `413 MB`, exposes a hidden duplicate buffer).

## Actionable Rule

1. Calibrate achievable memory bandwidth and build an exact per-role byte budget (`weights` vs `KV`) before selecting a quantization scheme.
2. Microbenchmark decode GEMV **realization ratio** (`measured_speedup / byte_reduction`) across W8 and W4 on actual model shapes.
3. Scope weight-only quantization by `M` (`W8` for `M = 1`, `BF16` for `M > 1`) whenever unified memory permits dual residency and prefill TTFT matters.
4. Test quantizing every projection role — including tied `lm_head` — directly against numerical parity gates rather than excluding roles by intuition.

## Verification & Falsifier

- Verify end-to-end teacher-forced top-1 parity (`>= 99%`, plus a negative control that fails) for every added quantized role, alongside separate decode (`ms/tok`), prefill (`TTFT`), and peak memory measurements.
- Cross-check analytical byte deltas against measured peak unified-memory deltas; investigate any unexplained discrepancy as a redundant buffer leak.

## Pitfalls

- **Cross-session ratio illusion:** Comparing a paired `B/A` ratio from a later session (`0.899`) against an earlier session (`0.790`) looks like a regression if baseline `A` itself got faster in between — always compare **absolute** `ms/tok` across sessions and reserve paired ratios for same-session A/B runs.
- Skipping `M`-scoping during initial evaluation hides a `~30%` prefill penalty that erodes total request latency on prompt-heavy workloads.

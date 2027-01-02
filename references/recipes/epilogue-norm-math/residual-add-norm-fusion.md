---
id: residual-add-norm-fusion
op: rmsnorm.residual_fused
technique: residual-add-rmsnorm-epilogue-fusion
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell) / Apple Silicon unified-memory GPU (M1-M5)
regime: B=1 autoregressive decode on pre-norm transformer blocks (eager vs GPU-graph-captured)
verdict: CONDITIONAL
effect: Fusing residual-add into RMSNorm removes 2*N_layers launches (1059 -> 987, -72 launches) and removes a 1-ULP top-1 flip via FP32 internal accumulation (99.2% -> 100%), but yields only sub-linear ~0.16 ms savings once a GPU graph already hides launch gaps (and neutral/regressive -1.05%..+0.34% e2e on unified-memory GPUs despite cutting local stage duration 6.63 -> 5.86 ms).
model-scope: dense pre-norm transformers (residual add directly feeding RMSNorm)
preconditions: Residual addition feeds directly into RMSNorm; pipeline has exposed inter-kernel launch gaps (eager dispatch or unhidden host-GPU bubbles) rather than already running inside a tight GPU graph; numerical parity allows keeping intermediate sum in FP32.
failure-modes: Expecting super-linear launch-reduction gains inside a captured GPU graph (where gaps are already hidden and only the tiny elementwise add's ~2 us GPU duration remains); treating reduced dispatch count or isolated stage GPU duration as proof of end-to-end speedup.
---

## Hardware & Mathematical Mechanism

Pre-norm transformer blocks execute `x_res = x + delta; y = RMSNorm(x_res)` twice per layer (`72` residual-add launches in a 36-layer model). Fusing both operations into a single CTA pass carrying `(residual, delta)` pairs:
1. Eliminates `2 * N_layers` kernel launches (`1,059 -> 987` launches/token on 36 layers).
2. Saves one global-memory round-trip of the hidden vector `x_res` (`2 * B * H * sizeof(bf16)` bytes—only a few kilobytes at `B = 1`).
3. **Numerical precision upgrade:** Holding `x_fp32 = bf16_to_fp32(x) + bf16_to_fp32(delta)` directly in `FP32` registers for the variance reduction eliminates an intermediate `BF16` rounding step—which removed a baseline 1-ULP argmax flip (`99.2% -> 100%` top-1 parity).

However, wall-clock payoff depends sharply on whether inter-kernel launch gaps are exposed:

| Execution Regime | Launch Cut | Local GPU Stage Impact | End-to-End Impact |
| --- | --- | --- | --- |
| Eager / gap-exposed (`sm_100`, `B=1`) | `-72` launches (`1059 -> 987`) | Saves launch gaps + tiny add | `13.60 -> 13.22 ms/tok` (`~1.03x`) |
| Captured GPU graph (`sm_100`, `B=1`) | `-72` launches | Gaps already hidden | Sub-linear: `~0.16 ms/tok` only |
| Unified-memory GPU (`B=1`, `P512/O128`) | `626 -> 399` (or `1099 -> 875` ops) | Stage GPU `6.63 -> 5.86 ms` | E2E flat/regressive (`+0.34%` to `-1.05%`, `1.049x` ratio, `8.2%` CV) |

## Actionable Rule

1. Measure the GPU busy fraction and inter-kernel gap exposure in `nsys` *before* fusing tiny `B = 1` residual adds into `RMSNorm`.
2. Deploy `fused_add_rmsnorm` when inter-kernel launch gaps are exposed (eager execution, dynamic shapes) or when reducing `FP32 -> BF16 -> FP32` rounding noise improves numerical stability—not as a primary latency lever on an already graph-captured, GEMM-bandwidth-bound decode loop.
3. Require end-to-end paired A/B wall-clock verification; never extrapolate a win solely from reduced kernel counts or isolated stage GPU duration.

## Verification & Falsifier

- Compare `nsys` launch count (`-2 * N_layers`) and idle-gap fraction vs busy GPU time before and after fusion.
- Check both wall-clock TPOT (paired AB/BA across >= 5 blocks) and numerical parity (verifying whether eliminating the intermediate `BF16` cast improves or shifts strict bit-exactness against a reference that rounds between add and norm).
- Falsifier: if GPU utilization is already near-saturated under GPU graph replay, removing `72` microsecond-scale adds saves at most `~0.1-0.2 ms/step` and cannot clear a meaningful e2e threshold.

## Pitfalls

- On a reference backend that explicitly rounds `x + delta` to `BF16` before `RMSNorm`, fusing in `FP32` improves mathematical accuracy yet breaks strict bit-for-bit equality with the unfused `BF16` reference.
- On unified-memory GPUs with concurrent command encoders, fusing `add + norm` can alter threadgroup sizing or memory scheduling enough to offset local stage savings in end-to-end wall time.

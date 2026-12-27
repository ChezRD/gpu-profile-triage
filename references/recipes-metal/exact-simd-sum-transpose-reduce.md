---
id: exact-simd-sum-transpose-reduce
op: attention.decode
technique: bit-exact-multi-key-transpose-butterfly-reduction
bottleneck: compute-bound
hardware: Apple Silicon unified-memory GPU (M5 Ultra, 80-core GPU, 96 GB)
regime: speculative-verify split-K attention pass 1, batch=1, L=3 query rows sharing 1 threadgroup (9 simdgroups), D=128, BF16 KV, ~100k keys
verdict: WIN
effect: Reduces 8 keys simultaneously in 17 shuffles instead of 40 while replaying hardware simd_sum's exact XOR butterfly order, speeding 8 chained 100k-key full-attention visits from 5.221 to 4.406 ms (1.185x, bit-identical) and lowering 100k-key TPOT by 3.6-5.0%.
model-scope: any
preconditions: Kernel is issue/latency-bound on its 32-lane simd_sum reduction chain rather than DRAM-bound; target GPU's simd_sum is empirically verified bit-identical to a known shuffle tree; TK partial dot-product sums fit in registers without spilling; long key blocks amortize the transpose.
failure-modes: Assuming simd_sum's reduction order without a runtime probe (wrong orders mismatch ~1.29M / 2.1M lanes); choosing TK too large for registers (TK >= 10 spills for D=128; TK=16 drops to 0.56x); applying to short-window or DRAM-bound attention; staging K/V through threadgroup memory when cache already serves reuse (0.82-0.95x).
---

## Hardware & Mathematical Mechanism
When multiple speculative-verify query rows (`L = 3`) share one threadgroup (9 simdgroups), K/V reads are reused across simdgroups from device cache, shifting long-context (`~100k` keys) split-K pass 1 from DRAM-bound to **reduction issue/latency-bound**:
- Diagnostic copies at `~100k` keys (`662 us/visit` baseline vs `420 us` theoretical read floor): removing `simd_sum` accelerates `1.23x`; loads-only accelerates `1.41x` (`~470 us` loads-only, `~570 us` compute-only). Staging K/V through threadgroup shared memory is bit-exact but slower (`0.82–0.95x`) because hardware L1/device cache already serves the 9-simdgroup K/V reuse.

Standard per-key reduction invokes one 32-lane `simd_sum` (5 shuffle levels, only 1 useful output lane per key) per key—`5 * TK` shuffles for `TK` keys. On this GPU, hardware `simd_sum(float)` is bit-identical to an ascending XOR butterfly with offsets `1, 2, 4, 8, 16` (`0` mismatches in `6.3M` lanes), whereas descending offsets `16..1`, `shuffle_down`, and swapped operand order each mismatch `~1.29M / 2.1M` lanes.

Given the exact tree, `TK` keys (power of two `<= 32`) can be reduced jointly via a **transpose-reduce**:
1. At butterfly level `2^lev`, each lane retains the half of its active partials selected by `(lane_id >> lev) & 1` and exchanges the complementary half with `lane_id ^ (1 << lev)`. Every floating-point addition receives the exact same two operands in the exact same order as standalone `simd_sum`.
2. Once each lane holds 1 scalar, the remaining standard butterfly levels complete the reduction, and each key's final sum is broadcast from its bit-reversed owner lane.
3. For `TK = 8`: `4 + 2 + 1 + 2 = 9` butterfly shuffles plus `8` broadcasts = **17 shuffles instead of 40** (`5 * 8`).

Raising register tile `TK` from `4 -> 8` reduces 8 chained 100k-key visits from `5.221 -> 4.406 ms` (`1.185x`, `~551 us/visit` vs `420 us` read floor) with bit-identical outputs (`0` diffs across pass 1, pass 2, verify cycles, and rollbacks), yielding `-3.6%` to `-5.0%` 100k-key TPOT (`-2.29%` full multi-context suite).

## Actionable Rule
1. Prove the reduction bound first using isolated diagnostic kernels (loads-only, compute-only, no-reduction) on real KV lengths before rewriting reductions.
2. Probe hardware `simd_sum(float)` at process startup (`~256k` wide-dynamic-range lanes) against the ascending XOR butterfly (`1, 2, 4, 8, 16`) and fail closed to standard `simd_sum` on any mismatch.
3. Generate the transpose-reduce for power-of-two `TK <= 32` while keeping attention bias, online max, `exp`, denominator sum, and output accumulation strictly per-key in original key order.
4. Route exclusively to long full-attention contexts (`>= 10k–100k` keys); cap `TK` below the register spill cliff (`TK = 8` for `D = 128`).

## Verification & Falsifier
- **Hardware tree probe:** Require `0 / 256k` lane mismatches between native `simd_sum` and the bit-exact butterfly across wide-exponent floats before enabling the fast path.
- **Bitwise verification:** Assert bit-exact output equality across pass 1, pass 2, multi-row speculative verify cycles, and rollback paths against sequential decode.
- **Register & timing sweep:** Sweep `TK in {2, 4, 8, 16}` measuring visit latency and register occupancy; reject any `TK` showing spill slowdown (`TK >= 10` on `D = 128`).

## Pitfalls
- **Short-key dilution:** Gains shrink to `1.05x` at 10k keys and `0.98–1.02x` on 1024-key sliding windows; do not dispatch transpose-reduce on short windows.
- **Register spill cliff:** `TK = 16` spills registers and regresses to `0.56x`.
- **Non-portable tree assumption:** Different GPU generations or compilers may lower `simd_sum` with a different reduction tree; never ship without the startup runtime probe.
- **Counterproductive alternatives:** Register double buffering (`1.07–1.12x`, regresses at 10k), mapping one simdgroup per row across all GQA heads (`0.69–0.76x`), and threadgroup K/V staging (`0.82–0.95x`) all underperform transpose-reduce here.

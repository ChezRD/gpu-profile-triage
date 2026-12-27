# `linearized-atomicmax-top2-and-preshuffled-imma-lmhead-screen`

- **Op:** `gemm.lm_head`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** A lock-free 2-instruction `atomicMax` sequence (`old = atomicMax(&best[0], v); atomicMax(&best[1], min(old, v));`) tracks the **exact 2nd-largest lower bound** across any atomic linearization (including ties, `0` locks/SMEM); pairing warp-coalesced `FlatK16B` `uint4` bitplane loads + warp Top-2 pre-reduction beats 1-thread/row byte-strided `uint8_t` bitplane + per-thread `atomicCAS` by **`3.24×`** (`537.52 -> 166.03 us`, `72.4 -> 234.3 GB/s`) on `sm_89`.

## Mechanism & Math
1. **Lock-free exact Top-2 `atomicMax` linearization proof:**
   - Map any FP32 lower bound `lo` to a monotone order-preserving signed integer via `float_to_ordered_i32(f) = (i < 0) ? (i ^ 0x7FFFFFFF) : i`.
   - Every producer executes:
     ```cpp
     int old = atomicMax(&best[0], v);
     atomicMax(&best[1], min(old, v));
     ```
   - **Proof of exactness:** Consider the global serialization of all `atomicMax(&best[0], v)` calls, and let `v_(1) >= v_(2)` be the true largest and second-largest values. Whichever call writes the winning `v_(1)` sees `old <= v_(2)` and forwards `min(old, v_(1)) = old`; the **other** call (`v_(2)`, even when `v_(2) == v_(1)`) either arrives *before* `v_(1)` (so `v_(1)`'s call receives `old == v_(2)` and submits `v_(2)` to `best[1]`) or arrives *after* `v_(1)` (so its own call sees `old == v_(1)` and submits `min(v_(1), v_(2)) = v_(2)` to `best[1]`). No value strictly greater than `v_(2)` is ever submitted to `best[1]`, and `v_(2)` is guaranteed to be submitted at least once -> **exact Top-2 with zero locks, zero histograms, and zero SMEM!**
2. **Pre-reduced warp Top-2 + `FlatK16B` coalescing vs byte-strided `atomicCAS` (`ANTI`):**
   - **Anti-pattern:** Scanning a row-major `[V, K_bytes]` bitplane with 1 thread/row reading `uint8_t` (`rp[b]`) triggers uncoalesced 1-byte strided transactions (`256B` stride between lanes -> `32` sectors/warp!), and firing an unreduced per-thread global `atomicCAS` `atomicMaxFloat` stalls L2 atomic pipelines across all `151,936` vocab rows (`72.4 GB/s`!).
   - **Fix:** Store bitplanes transposed as `FlatK16B` `[K_bytes/16, V]` (`uint4` per vocab row, 100% coalesced `LDG.128` across a warp) — or pre-shuffle `Q8` rows offline into `m16n8k32` `(tile, k32, lane, reg)` A-fragment order (`0` SMEM, `0` `ldmatrix`) — and reduce Top-2 across each warp with 5 `SHFL.BFLY` steps before issuing **1 pair of `atomicMax` per 32 rows** (`32×` fewer L2 atomics).
   - For `K > 2` exact screening, bin `float_to_ordered_u32(lb) >> 16` into a 65,536-bin histogram, scan 256 chunks in 1 CTA, and clear all 64K bins in the epilogue (`0` `cudaMemsetAsync` in CUDA Graphs).

## Actionable Rule
1. For exact `K = 2` vocabulary screening (greedy + runner-up / single banned token), use order-preserving `int32` + warp-reduced 2-instruction `atomicMax` Top-2 instead of `atomicCAS` loops or 64K histograms.
2. Never scan bitplane LM-head weights with 1-thread/row `uint8_t` strided reads or per-thread global `atomicCAS`; store bitplanes `FlatK16B` (`[K_bytes/16, V]`, `uint4` coalesced) or pre-shuffled MMA A-fragments, and pre-reduce per warp/CTA before hitting global `atomicMax`.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `V = 151,936, K = 2,048`):**
  - Lock-free 2-instruction `atomicMax` Top-2 exactness across `151,936` elements:
    - Random floats: `want=(21.474791, 21.474346)` vs `got=(21.474791, 21.474346)` (**`exact=1`**).
    - Duplicate global max (tie): `want=(42.500000, 42.500000)` vs `got=(42.500000, 42.500000)` (**`exact=1`**).
    - Monotonic ascending (worst-case contention): `want=(101.935013, 101.934006)` vs `got=(101.935013, 101.934006)` (**`exact=1`**).
  - Bitplane LM-head scan (`38.9 MiB > L2`):
    - `ANTI` (1-thread/row `uint8_t` + per-thread `atomicCAS`): `537.52 us` (`72.4 GB/s`).
    - `WIN` (`FlatK16B` `uint4` coalesced + warp Top-2 `atomicMax`): **`166.03 us` (`234.3 GB/s`, `3.24×` speedup!)**.
- **Falsifier:** For `K > 2` (e.g., `topK = 16..64` sampling), the 2-register `atomicMax` trick does not generalize cleanly; switch to the self-resetting 65,536-bin ordered-FP32 histogram.

## Pitfalls
- Initialize `best[0]` and `best[1]` to `-0x7FFFFFFF` (`INT_MIN + 1`, NOT `0` and NOT `0x80000000` if signed negation is used!) before each pass, or negative logits will never update `best`.
- Beware `-0.0f` vs `+0.0f` under `float_to_ordered_i32`: `-0.0f` maps to `-1` (`0xFFFFFFFF`) while `+0.0f` maps to `0`, which preserves ordering cleanly (`-0.0f <= +0.0f`), and avoid `NaN` inputs which sort above `+inf`.

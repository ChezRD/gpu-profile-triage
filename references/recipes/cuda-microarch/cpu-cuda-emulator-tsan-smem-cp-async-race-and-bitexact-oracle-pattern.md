# `cpu-cuda-emulator-tsan-smem-cp-async-race-and-bitexact-oracle-pattern`

- **Op:** `cuda.kernel`
- **Bottleneck:** `measurement`
- **Backend:** `cuda,cpu`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Linking a fiber-based CPU CUDA emulator with `-fsanitize=thread -fno-lto -fno-builtin-{memcpy,memmove,memset}`, `PT_TLS` static SMEM tracking, in-flight `cp.async` byte-range checks (including issuing-lane source-write refusal), interleaved multi-block scheduling (`overlap_1000` `1000/1000` hardware repro), and pure-integer `fdiv_rn`/`fsub_rn` catches SMEM/`cp.async`/barrier races that `compute-sanitizer 13.5` misses on `sm_89` without needing a GPU.

## Mechanism & Architecture
1. **TSan-Backed Shared-Memory & `cp.async` Race Detection on CPU:**
   - Compile checked targets with `-fsanitize=thread -fno-lto -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset` so byte-level loads, stores, and fixed-size `memcpy`/`memmove`/`memset` into dynamic and static (`PT_TLS` / registered) `__shared__` arrays are intercepted cleanly.
   - Model CUDA memory ordering accurately: `__syncwarp` orders a warp's lanes and `__syncthreads` orders a block, whereas shuffles/votes order **nothing** (`__shfl_sync` without `__syncwarp()` flags immediately).
   - Track **in-flight `cp.async` byte ranges** from issue to `wait_group`: reject overlapping reads/writes/atomics/`ldmatrix` by any other thread even across barriers, **and** reject writes by the issuing lane to registered source buffers of pending `cp.async` copies before the store completes.
   - **UB trap in CPU warp sync:** never pass `nullptr` with size `0` to `memcpy` during warp synchronization (`UBSAN`/C++ UB).
2. **Interleaved Multi-Block & Explicit Barrier-Round Checking:**
   - Running blocks strictly sequentially hides cross-block races and handshakes: on `sm_89`, `g[b] = 1; __syncthreads(); r[b] = g[b ^ 1];` returned `(1, 1)` in **`1,000 / 1,000`** hardware runs (impossible sequentially, reproduced deterministically with `active_blocks = 2` interleaved fiber slots and saved/restored per-block SMEM).
   - Tagging barrier sites and explicit loop rounds catches divergent `__syncwarp` sites/rounds and cross-iteration barrier mismatches that `synccheck 13.5` misses on `sm_89` due to `ptxas 13.5` `BSSY`+`CALL.REL.NOINC` thunks.
3. **Host-Independent Bit-Exact Numerical Oracles:**
   - Implement `div.rn.f32` (`fdiv_rn`) and `sub.rn.f32` (`fsub_rn`) with 64-bit integer significand arithmetic + exact sticky remainder bit (zero `<fenv.h>` dependency) so oracle results are invariant across all 8 host FP environments (`4 fesetround() x 2 FTZ/DAZ`). **Caveat:** caller expressions evaluated *before* calling the helper (plain `a * b`) still inherit host rounding/FMA contraction unless built with `-ffp-contract=off` (and `FLT_EVAL_METHOD == 0`, no `-ffast-math`).
   - **Block-scaled FP64 double-rounding trap:** summing wide-exponent `ue8m0` halves into `double` and casting `(float)((double)d + sum)` can double-round when `d` and a tiny second half differ by `>= 53` bits (e.g., `d=1.0`, `h0=2^-24`, `h1=2^-60` drops `2^-60` on `(double)1.0 + sum`, rounding to `1.0f` instead of `1.0f + 2^-23`); use exact integer/Shewchuk accumulation for bit-exact oracles.

## Actionable Rule
1. **Pair GPU `compute-sanitizer` with static DRF (`faial`) or CPU TSan emulation** whenever kernels use static `__shared__` atomics, `cp.async`, multi-block handshakes, or divergent `__syncwarp` masks.
2. **Build bit-exact CPU reference oracles with pure-integer IEEE helpers + `-ffp-contract=off`** (never rely on host `fesetround()` or raw `double` intermediate sums across wide block-scale exponents).
3. **Guard zero-byte copies (`if (n > 0) memcpy(...)`)** inside emulator/harness synchronization paths.

## Verification & Falsifier
- Verify CPU race detector rejects `race_cpasync`, `race_static_shfl`, `static_atomic_add`/`max` vs plain read, `syncwarp_sites`/`syncwarp_round_skip`, and issuing-lane writes to pending `cp.async` sources with `SIGABRT`, while clean synchronized kernels pass with `0` false positives.
- Verify numerical oracles across all `4` host `fesetround()` modes and host FTZ/DAZ toggled on/off (`0` diffs across modes).

## Related Recipes
- [compute-sanitizer-cp-async-and-divergent-sync-hazards](compute-sanitizer-cp-async-and-divergent-sync-hazards.md)
- [sm89-vs-sm121a-tensor-core-truncation-satfinite-and-mma-sp-traps](../gemm-quant/sm89-vs-sm121a-tensor-core-truncation-satfinite-and-mma-sp-traps.md)
- [cuda-syncthreads-syncwarp-its-and-named-barriers](cuda-syncthreads-syncwarp-its-and-named-barriers.md)

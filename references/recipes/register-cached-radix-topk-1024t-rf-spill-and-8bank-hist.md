# `register-cached-radix-topk-1024t-rf-spill-and-8bank-hist`

- **Op:** `attention.sparse-index`
- **Bottleneck:** `register-pressure`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Declaring `uint32_t k_reg[66]` inside a `1024`-thread CTA radix Top-K kernel (`1024 × 66 = 67,584 > 65,536` physical SM registers on EVERY NVIDIA GPU) mathematically guarantees either `cudaErrorLaunchOutOfResources` (`89 regs` unconstrained) or forced local spills (`56 B` stack / `56 B` spill stores+loads under `__launch_bounds__(1024, 1)`); conversely, cutting to `512` threads while doubling `k_reg[128]` *still* spills `48 B` and runs **`1.43×` slower** (`103.2 vs 72.1 us`) — zero-spill register caching strictly requires `threads × (k_reg + ~24) <= 65,536` (`k_reg <= 40` at `1024t`, or `<= 100` at `512t`)!

## Mechanism & Math
1. **Hard architectural RF ceiling (`65,536` 32-bit regs/SM):**
   - Every NVIDIA SM from `sm_61` through `sm_120a` has exactly **`65,536` 32-bit registers**.
   - A single-CTA 4-pass 8-bit MSB radix Top-K kernel over `N = 65,536..67,584` sparse-attention blocks (`> 256K` tokens) often attempts to cache ordered-float keys in a thread-local array `uint32_t k_reg[PER_MAX]` to avoid 4 DRAM re-reads.
   - At `THREADS = 1024` and `PER_MAX = 66`, the array alone demands **`1024 × 66 = 67,584` registers** before counting loop/address/predicate GPRs (`+~25` regs/thread -> `91` regs total!).
   - Without `__launch_bounds__(1024, 1)`, `ptxas` compiles to `89` regs and the kernel **crashes at launch (`cudaErrorLaunchOutOfResources`)** (`1024 × 89 = 91,136 > 65,536`).
   - With `__launch_bounds__(1024, 1)`, `ptxas` caps registers at `64` and spills **`56 B` stack frame (`56 B` spill stores + `56 B` spill loads)** into L1/local memory, defeating the register-cache assumption.
2. **Naive `1024t -> 512t` trap:** Simply halving threads (`1024 -> 512`) while doubling `PER_MAX` (`66 -> 128`) for the same `N = 65,536` STILL exceeds `65,536` (`512 × (128 + 24) = 77,824 > 65,536`), spilling `48 B` at `128` regs while cutting latency-hiding warp count in half (`72.13 -> 103.22 us`, `1.43×` slower!).
3. **Companion `ANTI`: unamortized per-step FP8 bounding-box rebuild:** Building a hierarchical 16-block FP8 `[lo, hi]` bounding-box envelope from scratch on every decode step reads all `nb × D` pooled keys every call, completely negating its DRAM reduction; envelopes MUST be updated incrementally on KV append.

## Actionable Rule
1. Before sizing a register-cached radix Top-K array `k_reg[PER_MAX]`, check the physical RF budget: `THREADS × (PER_MAX + 24) <= 65,536`.
   - For `N <= 32,768`: `512` threads × `PER_MAX = 66` compiles to **`91` regs, `0 B` stack, `0` spills** (`62.61 us` on `sm_89`).
   - For `N > 40,000` (up to `67,584`): either stream keys from L2/DRAM on passes 0..1 (caching only the surviving `~10%` candidates after pass 0 in `k_reg[<= 32]`, `0 B` spills!) OR use a 2-stage multi-CTA radix/histogram select. Never rely on `1024t × k_reg[66]` or `512t × k_reg[128]`.
2. Privatize the 256-bin radix histogram across warp groups (`s_hist[8][256]`, `8 KiB`, `bank = (t >> 5) & 7`) whenever keys are highly skewed/clustered (e.g., uniform/zero-padded tails), and verify with `ptxas-matrix` (`0 B STACK`).
3. Maintain hierarchical bounding-box / coarse-block envelopes **incrementally on KV append** — never rebuild them over the full prefix inside decode.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `68 CTAs`, `N = 65,536` random FP32 keys, `topK = 2,048`, exact threshold parity `0xc0010171`):**
  - `1024t × k_reg[66]` (no `__launch_bounds__`): `89` regs -> **exceeds `65,536` RF (`91,136` regs -> launch failure!)**.
  - `1024t × k_reg[66]` (`__launch_bounds__(1024, 1)`): **`64` regs, `56 B` stack, `56 B` spill stores, `56 B` spill loads**, `72.13 us`.
  - `512t × k_reg[128]` (`__launch_bounds__(512, 1)`, 1-bank / 8-bank): **`128` regs, `48 B` stack, `44–48 B` spills**, `99.98 / 103.22 us` (**`1.43×` slower** than `1024t`!).
  - `512t × k_reg[66]` (`N = 32,768`, fits in RF!): **`91` regs, `0 B` stack, `0 B` spills**, **`62.61 us`**.
- **Falsifier:** On uniformly distributed random keys, 1-bank `s_hist[256]` (`99.98 us`) and 8-bank `s_hist[8][256]` (`103.22 us`) perform nearly identically because 256 bins spread random atomic updates cleanly; 8-bank privatization pays off specifically on skewed/low-entropy score distributions where many lanes collide on the same top histogram bins.

## Pitfalls
- Checking only `sizeof(k_reg)` in bytes (`264 B`) instead of `THREADS × (PER_MAX + 24)` hides the `65,536` SM RF ceiling until `ptxas` silently spills or CUDA returns `cudaErrorLaunchOutOfResources`.
- Remember that `k_reg[i]` indexed by a runtime variable `i` (not `#pragma unroll` with compile-time bounds) forces `ptxas` to place the **entire** array in local memory (`264 B` stack) even when `THREADS × PER_MAX < 65,536`!

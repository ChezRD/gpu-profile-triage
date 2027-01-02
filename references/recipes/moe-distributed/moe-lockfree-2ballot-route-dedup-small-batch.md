# `moe-lockfree-2ballot-route-dedup-small-batch`

- **Op:** `moe.routing`
- **Bottleneck:** `launch-overhead`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** For small-batch MoE decode/verify (`T * topK <= 64` route slots), replacing a separate `coalesce`/histogram kernel + global `Tile` buffer with inline lock-free `2× __ballot_sync + __ffsll + __popcll` route deduplication eliminates 1 launch and `100%` of SMEM/Tile overhead, beating `coalesce+gemv` by `1.12×–1.27×` (`12.13` vs `15.46 us`) and uncoalesced `M=1` by `1.92×` (`12.13` vs `23.32 us`) under high expert collision (`14/40` unique) — while regressing vs L2-warm `M=1` when low collision creates `n=4` straggler CTAs (`39.73` vs `33.64 us` at `22/40` unique).

## Mechanism & Math
During speculative verification (`T = 2..4`, `topK = 8..10`, total route slots `S = T * topK <= 64`), multiple tokens frequently select the same expert. Standard GPU MoE deduplication launches a dedicated `coalesce` or `bucket` kernel (`__shared__` histogram + prefix scan -> global `Tile[S]` struct) before launching the expert GEMV/GEMM. That adds a dependent kernel launch boundary (`~3–5 us`), global `Tile` write/read traffic, and extra workspace state.

When `S <= 64`, every CTA (`blockIdx.y = slot`) can deduplicate its own expert in **2 warp ballots** (`0 B` SMEM, `0` barriers, `0` extra launches):
```cpp
const int wl = threadIdx.x & 31;
const int expert = ids[slot];
unsigned lo = __ballot_sync(0xFFFFFFFFu, ids[wl] == expert);
unsigned hi = __ballot_sync(0xFFFFFFFFu, (wl + 32 < S) && ids[wl + 32] == expert);
unsigned long long mask = (unsigned long long)lo | ((unsigned long long)hi << 32);
if (__ffsll((long long)mask) - 1 != slot) return; // only first occurrence runs
int n = __popcll(mask);
```
Non-first occurrences exit immediately before touching weight DRAM (`~10` cycles), while the owning CTA iterates over all `n` matching slots (`slots[j] = __ffsll(mask) - 1; mask &= mask - 1;`) reusing each weight load `n×` in registers.

## Actionable Rule
1. Whenever small-batch MoE route slot count `S = T * topK <= 64` and expert weights exceed L2 (cold-DRAM reuse regime), replace separate `coalesce` kernels + `Tile` buffers with inline `2× __ballot_sync` + `__ffsll` + `__popcll` deduplication.
2. When deduplication mixes `n = 1` and `n = 4` CTAs in the same grid, apply a coprime slot permutation (`slot = (blockIdx.y * 13) % S` for `gcd(13, S) == 1`) or LPT ordering so adjacent long-running `n = 4` CTAs do not bunch at the wave tail.
3. For `S > 64` (prefill / large-batch MoE), use standard CTA histogram/prefix-scan bucketing into grouped `IMMA` tiles.

## Verification & Falsifier
- **Silicon probe (`sm_89 @ 2535 MHz`, `T=4, topK=10 => S=40`, `E=128`, `N=1024, K=768`, 2-layer weight ring, `0` parity errors across all outputs):**
  - High collision (`14/40` unique experts, `2.86×` reuse): `uncoalesced_M1 = 23.32 us` -> `smem_coalesce+gemv = 15.46 us` -> **`inline_2ballot = 12.13 us`** (**`1.92×` vs `M=1`**, **`1.27×` vs `coalesce+gemv`**).
  - Moderate collision (`22/40` unique, `6` experts with `n=4` stragglers): `smem_coalesce+gemv = 44.42 us` -> `inline_2ballot = 39.73 us` (**`1.12×` vs `coalesce+gemv`**), while `uncoalesced_M1` took `33.64 us` (because `M=1` spread the 4 tokens of the 6 hot experts across parallel CTAs hitting L2 instead of serializing 4× work into 1 straggler CTA).
  - SASS: `inline_2ballot` uses **`36` regs, `0 B` stack, `0 B` SMEM, `VOTE=2`**.
- **Falsifier:** If active experts fit inside L2 and collision rate is low (`unique/S > 0.55` with few high-multiplicity stragglers), serializing `n = 4` tokens into one CTA can lose to parallel L2-hit `M = 1`; benchmark both regimes or split `n > 2` tiles across CTAs.

## Pitfalls
- Guarding `ids[wl + 32]` only with `wl < S - 32` is mandatory to avoid out-of-bounds reads on the 40-element route array (`compute-sanitizer memcheck`).
- Passing a masked active mask instead of `0xFFFFFFFFu` to `__ballot_sync` breaks Volta+ ITS correctness (`SYNC-03`); always execute both ballots warp-uniformly before any `if` exit.

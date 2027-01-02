# `moe-warp-match-aggregated-routing-atomics`

- **Op:** `moe.activation`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Aggregating per-warp expert routing histogram and first-token updates via `__match_any_sync` + `__popc` + single-leader `atomicAdd`/`atomicMin` cuts skewed MoE routing latency 7.48× (`0.8104 -> 0.1084 ms` on `sm_89`) with 1.00× parity on uniform high-`E` routing.

## Mechanism & Math
In MoE token-to-expert coalescing (`group_coalesce`, routing histograms, LRU timestamp updates), each of the $32$ lanes in a warp typically writes `atomicAdd(&counts[e], 1)` and `atomicMin(&first_tok[e], tid)` to the same expert slot $e \in [0, E)$. Under skewed Zipfian routing where hot experts attract $25\%\text{--}50\%$ of tokens, lanes serialize in L2/global atomic units ($O(32)$ serialized RMW transactions per warp).

On Volta+ (`sm_70+`, including `sm_89`), `__match_any_sync(__activemask(), e)` computes the bitmask `peers` of all active lanes sharing expert `e` in one warp-collective instruction (`MATCH.ANY`):
- Each distinct expert group within the warp elects a single leader (`leader = __ffs(peers) - 1`).
- Lane intra-warp offset is `rank = __popc(peers & ((1u << lane) - 1u))` and group count is `total = __popc(peers)`.
- Only `lane == leader` executes `base = atomicAdd(&counts[e], total)` (and `atomicMin(&first_tok[e], tid)` when `tid` is monotonic within the warp), broadcasting `base` via `__shfl_sync(peers, base, leader)`.

This reduces global `ATOMG` pressure by $32 / K_{\text{unique\_in\_warp}}$ without extra shared memory or barriers.

## Actionable Rule
1. Replace per-thread `atomicAdd`/`atomicMin` in MoE token histograms, scatter-offset builders, and LRU recency updates with `__match_any_sync` warp aggregation when targeting `sm_70+`.
2. Guard `__activemask()` before any early-return branch so partially active tail warps compute exact peer masks without undefined behavior under Independent Thread Scheduling.
3. Retain a compile-time `#if __CUDA_ARCH__ >= 700` guard if `sm_61` is compiled in the same TU, or isolate in `sm_70+` rung files.

## Verification & Falsifier
- **Silicon probe (`sm_89`, `nvcc 13.4 -O3 -arch=sm_89`, 1M tokens):**
 - Skewed `E=16` (50%/25% hot experts): `0.8104 ms` (`16 regs`, `0 B` stack) $\to$ **`0.1084 ms`** (`14 regs`, `0 B` stack, **7.48× speedup**), bit-exact counts and `first_tok`.
 - Uniform `E=128`: `0.3310 ms` $\to$ `0.3315 ms` (**1.00× parity**).
- **Falsifier:** If `ncu` shows `l1tex__t_sectors_pipe_lsu_mem_global_op_atom` remains high or uniform `E >> 32` shows $>2\%$ regression, bypass warp aggregation when `E >= 256` and routing entropy is near uniform.

## Pitfalls
- Calling `__match_any_sync(0xFFFFFFFFu, e)` after an `if (tid < N) return;` early exit deadlocks partial tail warps on `sm_70+`.
- Assuming `leader`'s `tid` is the minimum in the peer group only holds when `tid` increases monotonically across warp lanes.

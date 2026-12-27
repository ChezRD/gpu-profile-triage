# `heavy-child-last-dfs-and-liveness-smem-recurrent-tree-verify`

- **Op:** `gdn.speculative-verify`
- **Bottleneck:** `smem-capacity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Speculative tree verification of recurrent/GDN states (`S=128`) using **heavy-child-last DFS** bounds live SMEM state checkpoints to `<= floor(log2 T)` (`<= 2` slots = `8 KiB` SMEM for all `T <= 14`, `0 B` DRAM snapshots); combined with **16-way single-warp split-CTA** mapping (`<<<dim3(hv, 16), 32>>>`, `512` CTAs vs `32`, `0` `__syncthreads()`), it delivers a **`17.52×` speedup** (`497.94 -> 28.43 us`, `relL2 = 1.66e-7`, `24 MiB -> 0 B` DRAM snapshots) on `sm_89`.

## Mechanism & Math
1. **Why naive recurrent tree verification collapses on consumer GPUs:**
   - **SM starvation:** Launching 1 CTA per recurrent head (`hv = 32` CTAs) leaves `2/34` SMs empty on RTX 4060 Ti (`0.94 CTAs/SM`) and cannot hide DRAM latency.
   - **Snapshot DRAM blowup:** Storing one global state snapshot per tree node `t in [0..T-1]` requires `T × hv × 128 × 128 × 4 B` (`24 MiB` for `T=12, hv=32`), turning a `2 MiB` read-only recurrent verification into `48 MiB` of DRAM snapshot reads + writes!
2. **Heavy-child-last DFS theorem (`<= floor(log2 T)` SMEM slots):**
   - For any rooted verification tree of $T$ nodes, traverse in DFS order visiting each branching node's **heaviest subtree last** and popping the parent's saved state from SMEM immediately *before* descending into that heaviest child.
   - Proof by induction: a node only needs a new checkpoint slot on top of the current stack when descending into a **non-heaviest** child, whose subtree has size $\le \lfloor T / 2 \rfloor$. Therefore max live stack depth is strictly $\le \lfloor \log_2 T \rfloor$: **`<= 2` slots for all $T \le 14$** (only `3` slots up to $T = 30$)!
   - Alternatively, for arbitrary pre-ordered trees (`N <= 16`), a linear-scan liveness allocator over `last_use[parent[s]] = s` reuses SMEM checkpoint slots with the same `0`-DRAM-snapshot property.
3. **16-way single-warp split-CTA (`0` `__syncthreads()`, `0` SMEM bank conflicts):**
   - Partition each `[128, 128]` head state into 16 row-groups of 8 rows (`<<<dim3(hv, 16), 32>>>` = `512` CTAs = `15 CTAs/SM` on `sm_89`).
   - 1 warp (`32` lanes) owns 8 rows × 4 cols/lane = `32` FP32 state registers/lane (`56` regs total, `0 B` stack, **`0` `__syncthreads()`**).
   - Lay out SMEM checkpoints as `s_save[2][32][32]` (`[slot][reg_idx][lane]`, `8,192 B` total) -> every save/restore is `32` consecutive **0-bank-conflict** `STS.32`/`LDS.32` ops!
   - Commit replays only the winning path's tokens (`d_win_slots[0..n_keep-1]`), leaving the live recurrent state completely untouched during failed branches (`non-mutating`).

## Actionable Rule
1. Never launch 1 CTA/head (`grid = hv`) or write `O(T)` global DRAM state snapshots for recurrent/GDN/SSM speculative tree verification.
2. Launch **16-way (or 8-way) single-warp split-CTAs** (`blockDim = 32`, `0` `__syncthreads()`) so active CTAs exceed `4 × sm_count`.
3. Compile the verification tree into a flat `DfsOp[T] = {node, restore_slot, save_slot}` schedule via heavy-child-last DFS (guaranteeing `<= floor(log2 T)` live slots) and store checkpoints in `[slot][reg_idx][lane]` SMEM (`0` bank conflicts, `0 B` DRAM snapshots).
4. For accepted-path KV compaction on the same tree, sort accepted nodes in topological order (`path[k] >= k`) so in-place compaction writes strictly downward without temporary buffers.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `hv=32, S=128, T=12` branching tree, `50` iters):**
  - `k_gdn_tree_global_snap` (`32 CTAs × 256t`, `T`-slot global DRAM snapshots = `24.0 MiB`): `497.94 us` (`40` regs, `1` barrier).
  - `k_gdn_tree_dfs_split_warp` (`512 CTAs × 32t`, `2`-slot `8 KiB` SMEM DFS, `0 B` DRAM snapshots): **`28.43 us` (`17.52×` speedup!)**, `56` regs, `0` barriers, `0 B` stack, **`relL2 = 1.66e-7`, `maxAbs = 1.86e-9`** (FP32 reduction-order parity).
- **Falsifier:** If `T = 1` (non-speculative single-token decode), no checkpoint stack is needed at all — keep the 16-way single-warp split-CTA geometry (`0` SMEM) directly for maximum SM saturation.

## Pitfalls
- Verify the DFS schedule pops (`restore_slot`) immediately *before* stepping the last child so the slot is freed before descending; forgetting to pop early increases stack depth from `floor(log2 T)` to `O(depth)` and overflows SMEM on deep chains!
- When `S = 128` and `s_save[slots][32][32]` exceeds `48 KiB` (`slots > 12`), check `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize)` — though heavy-child-last DFS guarantees `slots <= 3` even for `T = 30` (`12 KiB` SMEM).

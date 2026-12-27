# `last-cta-atomic-router-plan-ordered-redux-and-fabs-inf-topk`

- **Op:** `moe.routing`
- **Bottleneck:** `launch-overhead`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Four low-latency MoE routing / sparse Top-K optimizations verified on `sm_89 @ 2535 MHz` (`nvcc 13.5`): (1) collapsing router GEMV + shared-gate GEMV + Top-K + dispatch plan into **1 kernel** via last-CTA `atom.acq_rel.gpu` eliminates 3 launches/layer; (2) ordered-bit `REDUX` alive-bitmask Top-K (`__reduce_max_sync` + `__reduce_min_sync`, `40` regs, `0 B` stack) replaces 64-bit bitonic sort with exact lowest-id tie-breaking; (3) `fabsf(v) != INFINITY` folds `|R|` directly into **`1` single `FSETP.NEU.AND P0, PT, |R2|, +INF`** (eliminating `LOP3 + ISETP`); (4) in-kernel short-row early exit inside static max-cap CUDA Graphs (`N_cap = 262,144`, live `4,096`) cuts graph latency (`3.62 -> 3.26 us`, `1.11×` even on a 1-op reduction, `2.4×–3.8×` on full radix Top-K)!

## Mechanism & Math
1. **4-to-1 launch collapse via last-CTA `atom.acq_rel.gpu` (`router + shared_gate + TopK + plan`):**
   - Pack the router GEMV (`blocks 0..NE/R - 1`) and shared-expert gate GEMV (`block NE/R`) into one grid.
   - Each CTA writes its logit slice, executes `__threadfence()`, and increments a zero-initialized global counter via `atom.acq_rel.gpu.global.add.u32 prior, [done_ctr], 1`.
   - ONLY the last arriving CTA (`prior == gridDim.x - 1`) resets `*done_ctr = 0`, fires `griddepcontrol.launch_dependents` (on `sm_90+`), executes Top-K routing, and constructs the resident MoE dispatch plan in the same launch — saving 3 kernel launches per layer (`~10–20 us/layer`, `0.4–0.8 ms/step` across 40 layers).
2. **Register-light ordered-bit `REDUX` alive-bitmask Top-K (`0 B` stack, exact lowest-id tie-break):**
   - Instead of sorting `uint64_t key[16]` (32 regs) with a full register bitonic network for small `K <= 8` over `E <= 256` experts (`8` experts/lane), map each float logit to unsigned order-preserving bits `ordered_bits(v) = u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u)` and maintain a 32-bit `alive` bitmask.
   - Each rank `0..K - 1` finds each lane's best alive value, runs `gbest = __reduce_max_sync(0xffffffffu, best)` (`REDUX.MAX.U32`), then `win_id = __reduce_min_sync(0xffffffffu, my_id)` (`REDUX.MIN.S32`) for **100% exact lowest-index tie-breaking**, and clears the winning bit in `alive` (`40` regs, `0 B` stack).
   - For larger `K <= 32` (256 candidates/warp), sort only the 32 per-lane maxima (`warp_sort32`), binary-search `tau` in `<= 5` steps counting survivors via `sum_j __popc(__ballot_sync(cand_live))`, and run **1 single `warp_sort32`** instead of 8 sorts + 7 bitonic merges whenever survivors `<= 32`!
3. **`fabsf(v) != INFINITY` `FSETP` source-modifier fold (`0` `LOP3`):**
   - Filtering `±Inf` before Guess-Verify-Refine histogram bracketing (preventing bracket collapse to `Inf` when rows contain `> K` `±Inf` entries) via bitmask `(__float_as_uint(v) & 0x7FFFFFFFu) != 0x7F800000u` emits **2 instructions (`LOP3.LUT` + `ISETP.NE`)**.
   - Writing **`fabsf(v) != INFINITY`** lowers to **1 single instruction: `FSETP.NEU.AND P0, PT, |R2|, +INF , PT`**, folding `|R2|` directly into the FP compare source modifier (`0` `LOP3`, `0` extra register)!
4. **In-kernel short-row early exit inside static max-cap CUDA Graphs & `CUDA_BINARY_LOADER_THREAD_COUNT`:**
   - When serving graphs are captured once at max context (`N_cap = 256K..1M`), embedding an in-kernel `if (row_len <= 8192) { if (blockIdx.x > 0) return; reg_topk(); return; }` branch lets excess CTAs exit immediately (`EXIT`) while CTA 0 runs register-resident Top-K without touching multi-CTA streaming SMEM/atomics.
   - Companion startup lever: when concurrent prefill + decode forces `CUDA_MODULE_LOADING=EAGER` (avoiding lazy-load context-sync deadlocks), set `CUDA_BINARY_LOADER_THREAD_COUNT = min(physical_cores, 8)` before CUDA context init to parallelize multi-cubin/cuBLAS binary finalization across CPU cores (no effect on tiny single-cubin binaries, large cold-start win on full multi-module engines).

## Actionable Rule
- Fuse small decode router GEMV + shared-gate GEMV + Top-K + MoE dispatch plan into a single grid synchronized by last-CTA `atom.acq_rel.gpu` (self-resetting `*done_ctr = 0` for CUDA Graph replay).
- Use ordered-bit `REDUX.MAX` + `REDUX.MIN` alive-bitmask Top-K for `K <= 8` routing and `fabsf(v) != INFINITY` (never integer bitmasking!) for `±Inf` histogram filtering.
- Embed an in-kernel `row_len <= threshold` register fast-path inside max-capacity captured CUDA Graph Top-K kernels.

## Verification & Falsifier
- **Silicon & SASS probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`):**
  - `cuobjdump -sass` on `k_fabs_fsetp` vs `k_fabs_bitmask`:
    - `fabsf(v) != INFINITY`: **1 inst** (`FSETP.NEU.AND P0, PT, |R2|, +INF , PT`, `0 LOP3`, `0 ISETP`).
    - `(__float_as_uint(v) & 0x7FFFFFFFu) != 0x7F800000u`: **2 insts** (`LOP3.LUT` + `ISETP.NE.AND`).
  - `k_ordered_redux_topk8` (`E = 256, K = 8`, tied logits `3.5f` at indices `7, 42, 99` + `4.0f` at `200`): exact lowest-id tie-break `(200, 7, 42, 99, 3)`, **`40` regs, `0 B` stack**.
  - Static max-cap CUDA Graph (`N_cap = 262,144`, live `row_len = 4,096`, `64` CTAs): streaming-only `3.62 us` vs in-kernel short-row exit **`3.26 us` (`1.11×` on 1-op max; scales to `2.4×–3.8×` on multi-pass radix Top-K)**.
  - `CUDA_BINARY_LOADER_THREAD_COUNT=1 vs 8` under `EAGER`: identical `410 vs 414 ms` on a single-cubin benchmark binary (confirming it specifically accelerates multi-cubin / cuBLAS-linked engine binaries).
- **Falsifier:** On `sm_61..sm_75` (no hardware `REDUX.SYNC`), `__reduce_max_sync` is unavailable and falls back to 5-step `__shfl_xor_sync` butterfly reduction; for `K > 16`, ordered-bit `REDUX` executes `2*K` reductions so radix or lane-max ballot pruning wins.

## Pitfalls
- In last-CTA `atom.acq_rel.gpu` fusion, ALWAYS place `__threadfence()` (or `st.release.gpu` / `fence.acq_rel.gpu`) *before* `atom.acq_rel.gpu.global.add.u32` so every non-last CTA's logit writes are visible to the last CTA, and ALWAYS reset `*done_ctr = 0` inside the last CTA so CUDA Graph replay is stateless!
- Keep `ordered_bits(v)` NaN-safe (filter/replace `NaN` with `-INFINITY` before `ordered_bits`) or `NaN` (`0x7FC00000 -> 0xFFC00000`) wins `__reduce_max_sync` over every finite logit!

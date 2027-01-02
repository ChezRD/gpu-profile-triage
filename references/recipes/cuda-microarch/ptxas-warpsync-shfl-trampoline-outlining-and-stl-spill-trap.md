---
id: ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap
op: cuda.kernel
bottleneck: register-pressure
backend: cuda
verdict: ANTI
source: core
evidence: empirical
confidence: high
applies_to:
  - CUDA 13.x (`ptxas 13+`) targeting `sm_80` / `sm_86` / `sm_89` kernels with `#pragma unroll` and warp shuffles (`__shfl_*_sync` or inline PTX `shfl.sync.{idx,up,bfly}`) inside divergent branches
  - High-register-pressure kernels (`maxrregcount` or large live register sets) exhibiting unexpected `STL [R1+0x4], R0`, `LDL.LU R0, [R1+0x4]`, and hundreds to thousands of `CALL.REL.NOINC -> RET.REL.NODEC` instructions
avoid_when:
  - "`shfl.sync` executes warp-uniformly outside divergent control flow (full warp active, consumer write predicated via `SEL`) — `ptxas 13.5` emits `0 CALL.REL.NOINC` and `0 RET.REL.NODEC` across `sm_80`, `sm_89`, and `sm_120a`"
  - "Target is consumer Blackwell (`sm_120a`), where `ptxas 13.5` does not run this divergent-shuffle outlining pass (`0 CALL`, `0 RET` even inside divergent branches)"
---

# `ptxas 13+` `WARPSYNC + SHFL` Trampoline Outlining & `STL`/`LDL.LU` Spill Trap

## Summary
On `sm_80..sm_89`, `ptxas 13+` outlines warp shuffles (`shfl.sync.{idx,up,bfly}`) placed **inside divergent control flow** — OR called with a **lane-varying subgroup mask** (`0xFu << (lane & ~3u)`) — into shared `WARPSYNC` slowpath trampolines (`CALL.REL.NOINC -> WARPSYNC + SHFL + RET.REL.NODEC`, or `WARPSYNC.COLLECTIVE` on `sm_90+`/`sm_100+`). Under register pressure (`maxrregcount` or large live state) combined with `#pragma unroll`, `ptxas` inserts **`STL`/`LDL.LU` stack spills inside the shared trampoline**. Hoisting `shfl.sync` outside divergent branches (`CALL=0, RET=0`, `1.8x-3.3x` smaller `.text`), and gating converged full warps in sub-warp quant reductions via `if (__activemask() == 0xffffffffu)` -> constant `0xffffffffu` (`1.45x` faster on `sm_89`: `57.80 -> 39.98 us`, `17 -> 15` regs), eliminates `WARPSYNC` serialization completely.

## Mechanism & Measured Proof (`nvcc 13.5`, `cuobjdump -sass`)

Controlled 4-way probe (`64x` unrolled loop, non-volatile `asm("shfl.sync.idx.b32 ...")`, `20` live accumulators) compiled across `sm_80`, `sm_89`, and `sm_120a`:

| Mode | Control Flow & Mask | `sm_80` / `sm_89` (`maxr=None`) | `sm_80` / `sm_89` (`maxr=40`) | `sm_120a` (`maxr=None / 40`) |
|---|---|---|---|---|
| **A (divergent + dynamic)** | `if (lane < lim) shfl(__activemask(), ...)` | `64` `CALL.REL.NOINC` -> `RET.REL.NODEC` (`0` spill) | **`63` `CALL` -> spilling trampoline (`STL=68`, `LDL=7`)** | `0 CALL`, `0 RET` (`0` / `0` spill) |
| **B (divergent + `0xFFFFFFFF`)** | `if (lane < lim) shfl(0xFFFFFFFFu, ...)` | `64` `CALL.REL.NOINC` -> `RET.REL.NODEC` (`0` spill) | **`63` `CALL` -> spilling trampoline (`STL=4`, `LDL=6`)** | `0 CALL`, `0 RET` (`0` / `0` spill) |
| **C (uniform + `0xFFFFFFFF`)** | `x = shfl(0xFFFFFFFFu, ...); dst = pred ? f(x) : dst;` | **`0 CALL`, `0 RET`** (`1.8x-3.3x` smaller `.text`) | **`0 CALL`, `0 RET`** (no trampoline spill) | `0 CALL`, `0 RET` |
| **D (uniform + dynamic)** | `x = shfl(__activemask(), ...); dst = pred ? f(x) : dst;` | **`0 CALL`, `0 RET`** | **`0 CALL`, `0 RET`** (no trampoline spill) | `0 CALL`, `0 RET` |

Exact `sm_89` (`maxrregcount=40`, `nvcc 13.5`) SASS emitted for the shared Mode A trampoline (invoked `63x` via `CALL.REL.NOINC 0x5720`; real unrolled multi-stage kernels hit `1,400+` `CALL.REL.NOINC` sites into `3` shared trampolines):
```sass
/*5720*/  STL [R1+0x10], R2 ;               // <-- stack spill on EVERY CALL.REL.NOINC!
/*5730*/  STL [R1+0xc], R0 ;
/*5740*/  WARPSYNC R17 ;
/*5750*/  IMAD.MOV.U32 R2, RZ, RZ, 0x1f ;
/*5760*/  LDL.LU R0, [R1+0x8] ;
/*5770*/  SHFL.IDX PT, R21, R0, R21, R2 ;   // also occurs for SHFL.UP (__shfl_up_sync)
/*5780*/  LDL.LU R2, [R1+0x10] ;            // <-- local-memory reload before return!
/*5790*/  LDL.LU R0, [R1+0xc] ;
/*57a0*/  IMAD.MOV.U32 R17, RZ, RZ, 0x0 ;
/*57b0*/  RET.REL.NODEC R16 0x0 ;
```
With `28` live accumulators (`96x` unroll, `maxrregcount=48`), divergent `shfl.sync.up` / `shfl.sync.idx` inflates kernel size `4000-4176` insns (`96 CALL`, `98-110 STL`), whereas the exact same `96x` unrolled uniform shuffle compiles to `2256` insns (`0 CALL`, `0 RET`, `1.8x` smaller; `480` vs `1576` insns = `3.3x` smaller when `maxrregcount` is unconstrained).

### Lane-Varying Subgroup Mask (`0xFu << (lane & ~3u)`) Trap
In 4-lane block-16/32 activation quantizers, passing a lane-varying mask `sfGroupMask = 0xFu << (lane & ~3u)` to `__shfl_xor_sync(sfGroupMask, v, 1|2)` defeats `ptxas`'s uniform-mask fast path on converged 32-lane warps (`mask != active_mask`), forcing `WARPSYNC` serialization. Because XOR `delta < k` never crosses aligned `k`-lane subgroups, guarding converged warps with `if (__activemask() == 0xffffffffu) { __shfl_xor_sync(0xffffffffu, ...); } else { __shfl_xor_sync(sfGroupMask, ...); }` lowers to `VOTEU.ANY + BRA.U` + direct `SHFL.BFLY`, speeding up `(256, 14336)` BF16 block-absmax quant **`1.446x`** on `sm_89 @ 2535 MHz` (`57.80 -> 39.98 us`, `17 -> 15` regs, `0 B` stack).

### `synccheck 13.5` Blind Spot on Outlined `bar.warp.sync` Thunks (`sm_89` Only)
- On `sm_89` (driver `620.85.02`, `CUDA 13.5`), `ptxas 13.5` lowers divergent `bar.warp.sync 0xffffffff` (`syncwarp_sites`, `syncwarp_round_skip`) through a `BSSY` + `CALL.REL.NOINC` thunk, causing **`compute-sanitizer --tool synccheck 13.5` to return `RC=0` (`0 errors`)** on real intra-warp barrier divergence (while other SM architectures or toolkits can deadlock or abort). Never treat `synccheck RC=0` alone as proof of warp-sync convergence when `BSSY`+`CALL.REL.NOINC` thunks are present; pair with `gpu_diag.py sync-check` / `faial --mode sync`.

## What Does NOT Fix It (Verified Dead-Ends)
1. **Switching `__shfl_*_sync` to non-volatile `asm("shfl.sync.idx.b32 ...")` or `asm("shfl.sync.up.b32 ...")`:** `ptxas 13+` outlines non-volatile inline PTX shuffles identically (`CALL=63..96`, `STL`+`LDL.LU` inside `RET.REL.NODEC`).
2. **Changing `__activemask()` to constant `0xFFFFFFFFu` while staying inside the divergent `if`:** Mode B still triggers `63-64` `CALL.REL.NOINC` trampolines and spills under register pressure (and violates `sm_70+` Independent Thread Scheduling convergence rules whenever lanes actually diverge!).
3. **Lowering optimizer level (`-Xptxas=-O2`):** Does not disable the outlining pass (`CALL=41, RET=1` unchanged in reproducer).

## Actionable Rule (Ranked by Impact)
1. **Uniformize `shfl.sync` (Root Fix — Mandatory for `sm_70+` ITS):** Move every `shfl.sync.{idx,up,bfly}` **outside** divergent `if` branches so all `32` warp lanes execute the shuffle unconditionally with `0xFFFFFFFFu`, and predicate **only** the consumer state update via `SEL` / ternary or a neutral element (`0` / `-INF`). Eliminates `100%` of `CALL.REL.NOINC` trampolines, removes all trampoline `STL`/`LDL.LU` spills, and shrinks `.text` by `1.8x-3.3x`.
2. **Cap `#pragma unroll` (`#pragma unroll 1` or `4`):** If divergent control flow cannot be refactored immediately, capping the unroll factor collapses live-set pressure and `.text` bloat below the trampoline spill threshold (`1` non-spilling thunk instead of `1,000+` spilling calls).
3. **Replace Hot `SHFL` Trees with SMEM `LDS.32` or Lane-Aligned Packing:** When a kernel already exceeds the `2.0 LSU/MMA` co-issue cliff or relies on heavy cross-lane permutation, moving the exchange into conflict-free SMEM (`LDS.32`/`LDS.128`) avoids both `ptxas` shuffle outlining and LSU/SHFL serialization.

## Verification
- Run `gpu_diag.py ptxas-matrix <target.cu> --archs sm_80,sm_86,sm_89,sm_90a,sm_100a,sm_120a`: any `CALL.REL.NOINC` targeting a trampoline that contains `STL`/`LDL` + `WARPSYNC`/`SHFL` fails closed with `SHFL_TRAMPOLINE_SPILL`, `OUTLINED_CALL`, and `SASS_SPILL` (never silently filtered as a benign micro-thunk).
- Inspect SASS directly via `cuobjdump -sass <cubin>` and confirm `0` `STL`, `0` `LDL`, and `0` `RET.REL.NODEC` trampolines after uniformizing shuffles.

## Related Recipes
- [zero-stack-local-spill-ban](zero-stack-local-spill-ban.md)
- [consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma](consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma.md)
- [sass-lsu-shfl-vs-lds-and-rf-parity-rules](sass-lsu-shfl-vs-lds-and-rf-parity-rules.md)
- [vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap](vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap.md)

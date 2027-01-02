# `inline-ptx-early-clobber-and-pdl-const-restrict-acqbulk-elimination`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Three verified silent-bug / perf traps in low-level CUDA PTX & MoE kernels: (1) multi-instruction inline PTX writing an in-out `"+r"(c)` operand before finishing reads of `%1/%2` (e.g., `sm_60` `vmad` `dp4a`) aliases `%0 == %1` when `c == a`, **silently corrupting `3,919 / 4,096` (`95.7%`) results** (`0 / 4,096` with fresh `"=&r"(r)` early-clobber); (2) on `sm_90+` PDL (`nvcc 13.5`), marking a dependent input `const __restrict__` before `griddepcontrol.wait` causes `ptxas` to **completely delete `ACQBULK`** and hoist `LDG.E.CONSTANT` above the wait; (3) uncoalesced per-lane MMA `atomicAdd` MoE scatter runs **`2.10×` slower** (`11.14` vs `5.30 us`) than SMEM-staged coalesced stores.

## Mechanism & Math
1. **Inline PTX `"+r"` / missing `"=&r"` early-clobber corruption (`95.7%` failure!):**
   - In any multi-instruction inline PTX block where instruction 1 writes `%0` while instructions 2..4 still read inputs `%1` or `%2` (classic example: 4-instruction `sm_60` `vmad.s32.s32.s32` `dp4a` emulation):
     ```cpp
     // BUG: "+r"(c) allows %0 and %1 to share register %r6 when called as dp4a(a, b, a)!
     asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
         "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t" ...
         : "+r"(c) : "r"(a), "r"(b));
     ```
   - Generated PTX binds `%0 = %r6, %1 = %r6`: instruction 1 overwrites `%r6`, destroying bytes `.b1/.b2/.b3` of `a` before instructions 2..4 read them (**`3,919 / 4,096` silent corruptions!**).
   - **Fix:** Always use a **fresh early-clobber output `"=&r"(r)`** (`vmad %0, %1.b0, %2.b0, %3; ... : "=&r"(r) : "r"(a), "r"(b), "r"(c)`). The `&` modifier guarantees `%0` is strictly disjoint from every input register (`%r10` vs `%r13, %r12`), yielding **`0 / 4,096` errors**.
2. **Hopper/Blackwell `sm_90+` PDL (`griddepcontrol.wait`) `const __restrict__` `ACQBULK` deletion:**
   - Programmatic Dependent Launch (`griddepcontrol.wait;`, lowered to Hopper SASS **`ACQBULK`**) allows a secondary kernel to preload independent weights `W` before waiting for the prior kernel's output `X`.
   - **Verified `ptxas 13.5` compiler bug/trap:** When the dependent buffer `X` is passed as `const uint32_t* __restrict__ X`, `nvcc` promises `ptxas` that `X` is read-only for the entire kernel lifetime (lowering reads to `LDG.E.CONSTANT`). `ptxas` therefore sees no modifiable memory reads after `griddepcontrol.wait`, **deletes `ACQBULK` completely from the binary**, and hoists `LDG.E.CONSTANT X` *before* `W` — silently reading stale data from the predecessor kernel!
   - **Two-sided compiler-proof PDL fix:** (a) Pass and read the dependent input `X` as a plain non-`const` pointer `T* X` (even a local `const T* __restrict__` cast after `griddepcontrol.wait` still causes `nvcc 13.5` to emit `LDG.E.CONSTANT`!), AND (b) tie preloaded independent weights `W` into a pre-wait `asm volatile("" : "+r"(keep) : "r"(w0 ^ w1))` dependency so `ptxas` neither sinks `W` past `ACQBULK` nor deletes `ACQBULK` (`/*0080*/ LDG W -> /*00a0*/ ACQBULK -> /*00b0*/ LDG X`).
   - **Companion PDL epilogue constructor hazard (`sm_100`/`sm_120a`):** Standard epilogue visitors (e.g. `ScalarBroadcast`) that eagerly dereference `scalar_ptrs[0][0]` in their constructor at kernel prologue execute `LDG` **before** epilogue warps call `griddepcontrol.wait`, reading stale upstream quantization scales (`80/80` runs corrupted even when producer warps waited!). Keep only the pointer in the constructor and defer `griddepcontrol.wait` + scale dereference (`ACQBULK -> LDG.E`, non-`const __restrict__`) to the consumer epilogue entry.
3. **Small-M MoE `SwapAB` anti-patterns (single-thread plan + dead SMEM + per-lane `atomicAdd` scatter):**
   - Launching a 256-thread plan kernel where thread `0` runs a serial `O(M × E)` nested loop, declaring unused SMEM tiles (`(void)s_tile_out;`) that still cap CTA occupancy, and scattering MMA output fragments directly via uncoalesced per-lane `atomicAdd` wastes `2.10×` epilogue latency vs staging in SMEM and issuing coalesced contiguous updates.

## Actionable Rule
1. On **every** multi-instruction inline PTX block where `%0` is written before the final read of any input operand, **always** bind `%0` to a fresh `"=&r"` (early-clobber) variable — never `"+r"` or bare `"=r"` — and unit-test aliased calls `(a, b, a)`, `(a, b, b)`, `(a, a, a)`, `(b, b, b)`.
2. For `sm_90+` PDL (`griddepcontrol.wait`), **never** annotate the predecessor-written input pointer as `const __restrict__` at kernel entry; keep it non-`const` until *after* `griddepcontrol.wait` and verify `ACQBULK` sits strictly between `LDG(W)` and `LDG(X)` in `cuobjdump -sass`!
3. Never issue uncoalesced per-lane `atomicAdd` directly from MMA output registers; transpose/stage through SMEM first (`2.10×` faster) and delete any unused `__shared__` arrays.

## Verification & Falsifier
- **Silicon / Compiler probes (`RTX 4060 Ti sm_89 @ 2535 MHz` + `nvcc 13.5 -arch=sm_90`):**
  - Inline PTX `vmad` `dp4a(a, b, a)` (`4,096` inputs): `"+r"(c)` -> **`3,919 / 4,096` (`95.7%`) silent corruptions** (`vmad %r6, %r6.b0, %r12.b0, %r6`); `"=&r"(r)` -> **`0 / 4,096` errors** (`vmad %r10, %r13.b0, %r12.b0, %r13`).
  - `nvcc 13.5 -arch=sm_90` `cuobjdump -sass` on `griddepcontrol.wait`:
    - With `const uint32_t* __restrict__ X`: **`0` `ACQBULK` instructions emitted!** `LDG.E.CONSTANT X` hoisted to `/*0090*/` ahead of `W` (`/*00a0*/`).
    - With non-`const` `uint32_t* X` before wait: `/*0080-0090*/ LDG.E W` -> **`/*00a0*/ ACQBULK`** -> `/*00b0*/ LDG.E X` (exact required ordering!).
  - MoE epilogue scatter (`M=32, D=2048, topK=8` on `sm_89`): uncoalesced per-lane `atomicAdd` = `11.14 us` vs SMEM-staged coalesced = **`5.30 us` (`2.10×` speedup)**.
- **Falsifier:** Single-instruction inline PTX (like a single `dp4a.s32.s32 %0, %1, %2, %3;`) reads all source operands before writing `%0`, so `"=r"` / `"+r"` is safe there; early-clobber `"=&r"` is strictly required once a PTX block has `>= 2` instructions writing `%0` early.

## Pitfalls
- Checking `vmad` / custom PTX only with distinct random inputs `(a, b, c)` misses `"=r"` / `"+r"` aliasing bugs 100% of the time; always include `c == a`, `c == b`, and `a == b == c` in parity tests!
- `asm volatile("griddepcontrol.wait;" ::: "memory")` does **not** override `const __restrict__` (`__ldg` / `LDG.E.CONSTANT` texture cache assumption) in `ptxas 13.5` — always inspect the actual `sm_90` SASS for `ACQBULK` placement!
